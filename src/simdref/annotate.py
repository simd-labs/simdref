"""Annotate assembly (``.s``) files with per-instruction summaries and perf.

Given GAS/AT&T-syntax assembly, emit an annotated ``.sa`` file where each
recognised instruction line carries a trailing ``# ...`` comment describing
what the instruction does plus latency / CPI figures pulled from the
simdref catalog.
"""

from __future__ import annotations

import json
import re
import sqlite3
import statistics
import string
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, Iterable, Iterator

from simdref import perf
from simdref.arm_instructions import _CONDITION_CODES
from simdref.asm_identity import isa_by_acceptance
from simdref.asmline import cut_asm_comment, line_spans, split_comment
from simdref.catkey import (
    IMMEDIATE_ACCEPT,
    ISA_FAMILY,
    LITERAL_ACCEPT,
    form_accept,
    isa_family as _isa_family,
    key_names_za_tile,
    names_za_tile,
    operands_of_key,
)
from simdref.lsp import NO_CATALOG_ROW, _classify_line, _document_arch, identity_keys
from simdref.models import InstructionRecord
from simdref.operands import strip_braces
from simdref.perf_sources import cores, merge
from simdref.regtable import REG_TABLE, reg_rows
from simdref.storage import load_instruction_from_db, load_instructions_by_mnemonic_from_db


class LineKind(str, Enum):
    BLANK = "blank"
    LABEL = "label"
    DIRECTIVE = "directive"
    COMMENT = "comment"
    INSTRUCTION = "instruction"


@dataclass(slots=True)
class AsmLine:
    kind: LineKind
    raw: str
    indent: str = ""
    mnemonic: str = ""
    operands: str = ""
    trailing_comment: str = ""
    address: int | None = None
    source_file: str | None = None
    source_line: int | None = None


# Instruction head without trailing comment: the '#' comment (and GAS-style
# annotations) is split off with str.partition — per the regex HOWTO, string
# methods beat a lazy re group for a fixed single-character cut.
def _instr_head(text: str) -> tuple[str, str, str] | None:
    """An instruction head: (indent, mnemonic, operands), or None."""
    n = len(text)
    i = 0
    while i < n and text[i] in " \t":
        i += 1
    if i >= n or not ("a" <= text[i] <= "z" or "A" <= text[i] <= "Z"):
        return None
    j = i + 1
    while j < n and (text[j].isascii() and (text[j].isalnum() or text[j] in "._")):
        j += 1
    if j < n and text[j] not in " \t":
        return None
    k = j
    while k < n and text[k] in " \t":
        k += 1
    return text[:i], text[i:j], text[k:]


def _is_label(text: str) -> bool:
    """A label line: a name then ':' (hex-letter addresses too, issue #61)."""
    n = len(text)
    i = 0
    while i < n and text[i] in " \t":
        i += 1
    if i >= n:
        return False
    head = text[i]
    if not (head.isascii() and (head.isalpha() or head in "._$")):
        return False
    j = i + 1
    while j < n and (text[j].isalnum() or text[j] in "._$"):
        j += 1
    return j < n and text[j] == ":"


# objdump listings (issue #65): one format detection per listing, then one
# rule per address line: the byte column holds next_address - address bytes.
# objdump right-aligns the address with spaces; a TAB right before it marks a
# relocation line ("-r") or a plain-asm label ("\tadd: ret"), not an address.
_HEX_DIGITS = frozenset(string.hexdigits)
_MNEMONIC_CHARS = frozenset(string.ascii_letters + string.digits + "._")


def _addr_line(line: str) -> tuple[int, int] | None:
    """An address line: ``(address, index after the ':')``, else None."""
    i = 0
    while i < len(line) and line[i] in " \t":
        i += 1
    if i and line[i - 1] == "\t":
        return None  # a TAB right before the address: a relocation or label line
    j = i
    while j < len(line) and line[j] in _HEX_DIGITS:
        j += 1
    if j == i or line[j : j + 1] != ":" or line[j + 1 : j + 2].strip():
        return None
    return int(line[i:j], 16), j + 1


def _is_hex_group(tok: str) -> bool:
    """A byte group: 2-digit byte, 4-digit halfword or 8-digit word."""
    return len(tok) in (2, 4, 8) and all(c in _HEX_DIGITS for c in tok)


# A byte column: a hex run before objdump's TAB, or before 2+ spaces once a
# terminal paste expanded the TAB. One group needs padding before the TAB
# ("fadd\td0" has none); a full llvm x86 column of 10+ bytes has none either.
def _padded_run(body: str) -> bool:
    """The hex run before objdump's TAB closes the byte column."""
    s = body.lstrip(" \t")
    for k in range(2, min(8, len(s)) + 1):
        if s[k : k + 1] == " " and all(c in _HEX_DIGITS for c in s[:k]) and _tab_tail(s[k:]):
            return True
    return False


def _tab_tail(t: str) -> bool:
    """Byte groups and padding after one space, then objdump's closing TAB."""
    pos = 0
    while True:
        j = pos
        while j < len(t) and t[j] == " ":
            j += 1
        if j < len(t) and t[j] == "\t":
            return True
        if t[pos : pos + 1] != " ":
            return False
        j = pos + 1
        while j < len(t) and t[j] in _HEX_DIGITS:
            j += 1
        if not 2 <= j - pos - 1 <= 8 or t[j : j + 1] not in (" ", "\t"):
            return False
        pos = j


def _pasted_run(body: str) -> bool:
    """The hex run before the 2+ space gap that a pasted byte column leaves."""
    s = body.lstrip(" ")
    for k in range(2, min(8, len(s)) + 1):
        if s[k : k + 1] == " " and all(c in _HEX_DIGITS for c in s[:k]) and _gap_tail(s[k:]):
            return True
    return False


def _gap_tail(t: str) -> bool:
    """Byte groups after one space, then a 2+ space gap and a non-space char."""
    pos = 0
    while True:
        j = pos
        while j < len(t) and t[j] == " ":
            j += 1
        if j - pos >= 2 and t[j : j + 1] and not t[j].isspace():
            return True
        if t[pos : pos + 1] != " ":
            return False
        j = pos + 1
        while j < len(t) and t[j] in _HEX_DIGITS:
            j += 1
        if not 2 <= j - pos - 1 <= 8 or t[j : j + 1] != " ":
            return False
        pos = j


def _token_starts(text: str) -> list[int]:
    """Start offsets of the whitespace-separated tokens of ``text``."""
    starts = []
    pos = 0
    for tok in text.split():
        pos = text.find(tok, pos)
        starts.append(pos)
        pos += len(tok)
    return starts


def _is_instr_head(head: str) -> bool:
    """An instruction head: a mnemonic, then optional whitespace operands."""
    if not head or head[0] not in string.ascii_letters:
        return False
    i = 1
    while i < len(head) and head[i] in _MNEMONIC_CHARS:
        i += 1
    return i == len(head) or head[i] in " \t"


def _file_format_name(line: str) -> str | None:
    """The objdump ``file format NAME`` header: the format name, or None."""
    start = 0
    while True:
        i = line.find("file format", start)
        if i < 0:
            return None
        start = i + 1
        if i and (line[i - 1] == "_" or line[i - 1].isalnum()):
            continue
        j = k = i + len("file format")
        while k < len(line) and line[k].isspace():
            k += 1
        if k <= j or k >= len(line):
            continue
        j = k
        while j < len(line) and not line[j].isspace():
            j += 1
        return line[k:j]


# objdump -S injects "file:line" comment lines before the instruction block.
def _objdump_source_marker(line: str) -> tuple[str, int] | None:
    """An objdump -S source marker "file:line": (file, line), or None."""
    s = line.strip()
    colon = s.rfind(":")
    if colon < 1 or s[0] == "/":
        return None
    number = s[colon + 1 :]
    if not number.isdecimal():
        return None
    file = s[:colon]
    # the old file first char class allowed ':', the rest could not contain it
    colons = file.count(":")
    if colons > 1 or (colons == 1 and file[0] != ":"):
        return None
    return file.strip(), int(number)


# Legal x86 prefix tokens objdump prints as words before the mnemonic
# ("data16 cs nopw ..."). The mnemonic is the first token after them.
_X86_PREFIX_TOKENS = frozenset(
    {
        "data16",
        "addr32",
        "cs",
        "ds",
        "es",
        "ss",
        "fs",
        "gs",
        "lock",
        "rep",
        "repe",
        "repne",
        "notrack",
        "bnd",
    }
)


# A bare line holding one prefix token is the prefix instruction by itself
# (issue #52 prefix padding, issue #60 class 4 silent drop). addr16/data32
# and the REX spellings join the set objdump prints before a mnemonic.
def _is_lone_rex(token: str) -> bool:
    """A lone REX prefix spelling ("rex", "rex.w"), full token."""
    rest = token[3:] if token.startswith("rex") else None
    if rest is None:
        return False
    return rest == "" or (
        rest.startswith(".") and rest[1:].isascii() and rest[1:].isalpha() and len(rest) <= 5
    )


_LONE_PREFIX_TOKENS = _X86_PREFIX_TOKENS | {"addr16", "data32"}

# Instructions that compilers print and that have no catalog row. The assembler
# makes several instructions of each RISC-V macro.
_FAR_JUMP = "Macro: auipc, jalr. The cost depends on the target."
_ROWLESS = {
    ("x86", "ffreep"): "Free an x87 register and pop the stack. No measured row.",
    ("riscv", "call"): _FAR_JUMP,
    ("riscv", "tail"): _FAR_JUMP,
    ("riscv", "jump"): _FAR_JUMP,
    ("riscv", "la"): "Macro: auipc, then addi or ld.",
    ("riscv", "lla"): "Macro: auipc, addi.",
    ("riscv", "la.tls.gd"): "Macro: auipc, addi.",
    ("riscv", "la.tls.ie"): "Macro: auipc, ld.",
    ("riscv", "li"): "Macro: lui, addi and slli as the value needs.",
}


def _strip_prefix_tokens(head: str) -> str:
    """Drop leading x86 prefix tokens; return the text from the mnemonic on."""
    rest = head.lstrip()
    while True:
        parts = rest.split(None, 1)
        # "{vex}" and "{evex}" are encoding hints of the assembler
        if len(parts) != 2 or not (
            parts[0].lower() in _X86_PREFIX_TOKENS or (parts[0][0], parts[0][-1]) == ("{", "}")
        ):
            return rest
        rest = parts[1]


def _objdump_body(line: str) -> str:
    """The text after the address colon, or the whole line when it has no address."""
    addr = _addr_line(line)
    return line[addr[1] :] if addr else line


def _opens_byte_column(body: str) -> bool:
    toks = body.split()
    run = _padded_run if "\t" in body else _pasted_run
    # A byte-only body is a GNU wrap continuation line, also a byte column.
    return run(body) or (bool(toks) and all(map(_is_hex_group, toks)))


def _objdump_shaped(body: str) -> bool:
    """objdump's address-column form: a TAB or a byte column after the colon."""
    return body.lstrip(" ")[:1] == "\t" or _opens_byte_column(body)


def _group_bytes(group: str) -> bytes:
    # shortcut: a 4-/8-digit group is a little-endian halfword/word value; upgrade for big-endian listings.
    return int(group, 16).to_bytes(len(group) // 2, "little")


_ObjdumpRecord = tuple[int | None, bytes | None, str, str | None]
_SYMBOL_HEADER = re.compile(r"[0-9a-f]{8,} <.*>:\s*$")


def _objdump_records(lines: list[str]) -> dict[int, _ObjdumpRecord]:
    """Parse an objdump listing: ``{line_index: (address, bytes, rest, bytehex)}``.

    ``rest`` starts at the mnemonic (prefix tokens kept); ``bytes`` is the
    encoding in memory order, or None when the listing has no byte column.
    ``bytehex`` is the column in the asm_identity contract: one 4-/8-digit
    group as printed (the word value), else memory-order 2-digit bytes.
    Returns ``{}`` when the lines are not an objdump listing (plain asm).
    Detection runs once per listing; then the byte column of each address
    line is the run of hex groups that holds next_address - address bytes.
    """
    content = [line for line in lines if line[:1] in " \t" and line.strip()]
    addr_lines = [line for line in content if _addr_line(line)]
    # A pasted fragment has no header: it is objdump-shaped when most content
    # lines are "addr:" lines with a TAB or a byte column after the colon (a
    # label with a same-line instruction, "\tadd: ret", has neither).
    shaped = [line for line in addr_lines if _objdump_shaped(_objdump_body(line))]
    has_header = any(_file_format_name(line) or _SYMBOL_HEADER.match(line) for line in lines[:10])
    if not has_header and not (content and len(shaped) * 2 > len(content)):
        return {}
    # --no-leading-addr still prints data addresses, and -S can print more source
    # lines than instructions: one instruction after an address decides.
    has_addr = any(
        next((_is_instr_head(tok) for tok in body.split() if not _is_hex_group(tok)), False)
        for body in map(_objdump_body, addr_lines)
    )
    probe = [_objdump_body(line) for line in (addr_lines if has_addr else content)[:50]]
    has_bytes = sum(map(_opens_byte_column, probe)) * 2 > len(probe)

    rows: list[tuple[int, int | None, str]] = []
    for index, line in enumerate(lines):
        addr = _addr_line(line)
        if addr:
            body = line[addr[1] :]
            toks = body.split()[:2]
            # A pasted relocation or label line lost its TABs but has no byte column
            # either; a pasted long llvm x86 column has no gap, so two groups count.
            if (
                not has_bytes
                or _objdump_shaped(body)
                or (len(toks) == 2 and all(map(_is_hex_group, toks)))
            ):
                rows.append((index, addr[0], body))
        elif not has_addr and line[:1] in " \t" and line.strip() and not line.strip().endswith(":"):
            rows.append((index, None, line))

    records: dict[int, _ObjdumpRecord] = {}
    last = None  # line index of the open instruction, for wrap folding
    for k, (index, addr, text) in enumerate(rows):
        starts = _token_starts(text)
        toks = text.split()
        run = []
        for tok in toks:
            if not _is_hex_group(tok):
                break
            run.append(tok)
        cum = [0]
        for tok in run:
            cum.append(cum[-1] + len(tok) // 2)
        nxt = rows[k + 1][1] if k + 1 < len(rows) else None
        want = nxt - addr if addr is not None and nxt is not None and nxt > addr else None
        # Without a byte column only data lines print bytes: the split must leave text.
        if want in cum[1:] and (has_bytes or cum.index(want) < len(toks)):
            n = cum.index(want)
        elif not has_bytes:
            n = 0
        elif cum[-1] and len(run) == len(toks):
            n = len(run)  # only hex groups: a continuation line or a last data line
        elif "\t" in text.strip(" "):
            # Last line of a block or no address: objdump ends the column with a TAB.
            n = min(len(text.lstrip(" \t").split("\t")[0].split()), len(run))
        else:
            # Pasted text: the column ends at the padding gap; no gap, no bytes.
            gap = len(text.lstrip(" ").split("  ")[0].split())
            n = gap if gap <= len(run) else 0
        # The split must leave a mnemonic or a directive: "fadd %st(1),%st" and
        # "addb $1" have no byte column although "fadd" and "addb" are hex.
        if n < len(toks) and not (toks[n].startswith(".") or _is_instr_head(toks[n])):
            n = 0
        col = b"".join(map(_group_bytes, run[:n])) if has_bytes else None
        if n == len(toks):  # wrap continuation: fold into the open instruction when contiguous
            if last is not None and addr is not None and col:
                a0, b0, rest0, _hex0 = records[last]
                if a0 is not None and a0 + len(b0 or b"") == addr:
                    b0 = (b0 or b"") + col
                    records[last] = (a0, b0, rest0, b0.hex(" "))
            continue
        rest = text[starts[n] :].rstrip()
        if not _is_instr_head(_strip_prefix_tokens(split_comment(rest)[0])):
            last = None  # data (".word"), "(bad)", "...": no instruction
            continue
        word = n == 1 and len(run[0]) > 2
        records[index] = (
            addr,
            col,
            rest,
            run[0].lower() if word else col.hex(" ") if col else None,
        )
        last = index
    return records


def _listing_records(lines: list[str]) -> dict[int, _ObjdumpRecord]:
    """_objdump_records for a whole input; plain asm with pasted objdump lines parses per line."""
    return _objdump_records(lines) or {
        index: rec
        for index, line in enumerate(lines)
        if (rec := _objdump_records([line]).get(0)) is not None
    }


def _parse_objdump_instr(line: str) -> tuple[int | None, str, str | None] | None:
    """One objdump line: ``(address, rest, bytehex)`` or None (single-line view of _objdump_records)."""
    rec = _objdump_records([line]).get(0)
    return None if rec is None else (rec[0], rec[2], rec[3])


_STATEMENT_LEAD = re.compile(r"""\s*(?:(?:[\w.$@]+|"[^"]*"):(?!:)|/\*.*?\*/)""")


def _statements(line: str) -> list[str]:
    """The statements of a plain asm line, without comments and leading labels."""
    out: list[str] = []
    for start, end in line_spans(line):
        part = line[start:end]
        while lead := _STATEMENT_LEAD.match(part):
            part = part[lead.end() :]
        part = part.strip()
        if part and out and out[-1].lower() in _X86_PREFIX_TOKENS:
            out[-1] += f" {part}"  # "lock; addl": the prefix belongs to the next statement
        elif part:
            out.append(part)
    return out


def parse_asm_line(line: str, *, track_positions: bool = False) -> AsmLine:
    stripped = line.rstrip("\n")
    return _asm_line(stripped, _objdump_records([stripped]).get(0), track_positions)


def _operand_text(text: str) -> str:
    if "/*" in text:
        text = cut_asm_comment(text, lambda before, after: True)
    return text.strip()


def _asm_line(stripped: str, obj: _ObjdumpRecord | None, track_positions: bool) -> AsmLine:
    """Classify one line; ``obj`` is its _objdump_records entry, or None."""
    if not stripped.strip():
        return AsmLine(LineKind.BLANK, stripped)
    bare = stripped.lstrip()
    if bare.startswith("#") or bare.startswith("//"):
        return AsmLine(LineKind.COMMENT, stripped)
    if bare.startswith("."):
        return AsmLine(LineKind.DIRECTIVE, stripped)
    if bare.startswith("Disassembly of "):
        # objdump section banner: "Disassembly of section .text:"
        return AsmLine(LineKind.COMMENT, stripped)

    # objdump input (workflow §1d: `objdump -d ... > file.s`) is a first-class
    # input. This runs before the label check: a hex-letter address ("b:",
    # "c:") otherwise reads as a label name (issue #61).
    if obj is not None:
        address, _bytes, rest, _hex = obj
        head, comment = split_comment(rest)
        m = _instr_head(_strip_prefix_tokens(head))
        if m:
            return AsmLine(
                kind=LineKind.INSTRUCTION,
                raw=stripped,
                indent=(stripped[: stripped.find(rest)] if rest in stripped else ""),
                mnemonic=m[1],
                operands=_operand_text(m[2]),
                trailing_comment=comment.strip(),
                address=address,
            )
    if track_positions:
        # In objdump mode, any other line is an objdump header, `-S` source
        # interleave, or an inline symbol annotation, never an AT&T
        # instruction. Bailing out here avoids classifying C++ source
        # keywords ("return", "if", "for", ...) as mnemonics.
        return AsmLine(LineKind.COMMENT, stripped)

    if _is_label(stripped):
        return AsmLine(LineKind.LABEL, stripped)

    head, comment = split_comment(stripped)
    indent = head[: len(head) - len(head.lstrip())]
    m = _instr_head(indent + _strip_prefix_tokens(head))
    if not m:
        return AsmLine(LineKind.COMMENT, stripped)
    return AsmLine(
        kind=LineKind.INSTRUCTION,
        raw=stripped,
        indent=m[0],
        mnemonic=m[1],
        operands=_operand_text(m[2]),
        trailing_comment=comment.strip(),
        address=None,
    )


# ---------------------------------------------------------------------------
# Catalog lookup
# ---------------------------------------------------------------------------


# Common AT&T size suffixes that may be absent from the catalog's Intel form.
_ATT_SUFFIXES = ("b", "w", "l", "q", "s", "d", "t")


def _lookup_variants(mnemonic: str) -> list[str]:
    """Candidate mnemonics to try against the catalog, in preference order."""
    base = mnemonic.lower()
    out = [base]
    # Strip a single trailing size suffix (AT&T style) if present.
    if len(base) > 2 and base[-1] in _ATT_SUFFIXES:
        trimmed = base[:-1]
        if trimmed not in out:
            out.append(trimmed)
    return out


# AArch64 condition-code branches: b.<cond>, no register table covers them.
# The vocabulary is the first spelling of each cond value in the A64 row table
# (cs/cc alias the hs/lo spellings the llvm-objdump printers print).
_A64_BCOND_CODES = frozenset(
    dict(reversed([(cond, code) for code, cond in _CONDITION_CODES])).values()
)


def _bcond_hits(text: str) -> int:
    """Count b.<cond> branch mnemonics with word boundaries on both sides."""
    count = 0
    i = text.find("b.")
    while i >= 0:
        tail = text[i + 2 : i + 4]
        before = text[i - 1 : i]
        after = text[i + 4 : i + 5]
        if (
            tail in _A64_BCOND_CODES
            and not (before and (before.isalnum() or before == "_"))
            and not (after and (after.isalnum() or after == "_"))
        ):
            count += 1
            i = text.find("b.", i + 4)
        else:
            i = text.find("b.", i + 2)
    return count


def _drop_symbol_annotations(text: str) -> str:
    """Drop objdump symbol annotations ("<x0+0x50>"): a target, never input."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        if text[i] != "<":
            out.append(text[i])
            i += 1
            continue
        j = text.find(">", i + 1)
        if j < 0:
            out.append(text[i:])
            break
        out.append(" ")
        i = j + 1
    return "".join(out)


def _drop_symbol_target(text: str) -> str:
    """Keep the symbol expression of "114 <f+0x40>", drop the target address.

    lane C6: the bare numeric offset must not reach llvm-mc."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        if text[i] != "<":
            out.append(text[i])
            i += 1
            continue
        j = text.find(">", i + 1)
        if j < 0:
            out.append(text[i:])
            break
        k = i
        while k > 0 and text[k - 1].isspace():
            k -= 1
        m = k
        while m > 0 and text[m - 1] in "0123456789abcdefABCDEF":
            m -= 1
        start = k
        if m < k:
            start = m
            if m >= 2 and text[m - 2 : m] == "0x":
                start = m - 2
        if i > start:
            out = out[: -(i - start)]
        out.append(text[i + 1 : j])
        i = j + 1
    return "".join(out)


def _voter_names():
    """The ISA vote spellings, derived from the a64/riscv rows of the table.

    The digit rules exclude wzr/xzr like the old regexes; v0-v31 stay
    arm-exclusive (bug-compatible: finding C3)."""
    excl_arm: set[str] = set()
    shared: set[str] = set()
    for name, rows in REG_TABLE.items():
        for klass, _width, family in rows:
            if family != "a64":
                continue
            if klass == "xw" and name[1:].isdigit() and int(name[1:]) <= 30:
                (excl_arm if name[0] == "w" else shared).add(name)
            elif klass == "v" and name[1:].isdigit() and int(name[1:]) <= 31:
                excl_arm.add(name)
    shared.add("sp")
    riscv = {
        name
        for name, rows in REG_TABLE.items()
        if any(k == "rvabi" and f == "riscv" for k, _w, f in rows)
        and not any(k == "fp" and f == "a64" for k, _w, f in rows)
    }
    riscv.discard("sp")
    riscv |= {"fp", "x31"}
    return frozenset(excl_arm), frozenset(shared), frozenset(riscv)


_EXCL_ARM, _SHARED, _RISCV = _voter_names()

# The register families simdref supports: REG_TABLE also carries ARM32 spellings.
_SUPPORTED_FAMILIES = frozenset({"x86", "a64", "riscv"})


def _foreign_operands(operands: str) -> bool:
    """True when the operands parse as no supported arch's operands.

    A ``$``-sigil register (the MIPS/PPC spelling) belongs to no supported
    arch, and a line whose register words all name unsupported families
    (ARM32's r0-r15, ip, pc) carries no supported evidence. A word absent
    from REG_TABLE is a symbol and stays neutral, and one supported-family
    register anywhere clears the whole line (issue #65 B2/B6).
    """
    unsupported = sigil = False
    i = 0
    n = len(operands)
    while i < n:
        if not (operands[i] == "_" or operands[i].isalnum()):
            i += 1
            continue
        j = i
        while j < n and (operands[j] == "_" or operands[j].isalnum()):
            j += 1
        if i > 0 and operands[i - 1] == "$" and not operands[i].isdigit():
            sigil = True
        else:
            families = {
                family for _klass, _width, family in REG_TABLE.get(operands[i:j].casefold(), ())
            }
            if families & _SUPPORTED_FAMILIES:
                return False
            if families:
                unsupported = True
        i = j
    return sigil or unsupported


def _isa_votes(text: str) -> tuple[int, int, int]:
    """(excl_arm, excl_riscv, shared) register votes of one instruction text."""
    excl_arm = excl_riscv = shared = 0
    i = 0
    n = len(text)
    while i < n:
        if not (text[i] == "_" or text[i].isalnum()):
            i += 1
            continue
        j = i
        while j < n and (text[j] == "_" or text[j].isalnum()):
            j += 1
        token = text[i:j]
        # '%' starts an AT&T register and '$' a sigil register of no
        # supported arch (MIPS/PPC): the name inside never votes (issue #65).
        if i == 0 or text[i - 1] not in "%$":
            if token in _EXCL_ARM:
                excl_arm += 1
            elif token in _SHARED:
                shared += 1
            elif token in _RISCV:
                excl_riscv += 1
        i = j
    return excl_arm, excl_riscv, shared


def detect_isa(lines: Iterable[str]) -> str | None:
    """Name the ISA the input speaks: ``"x86"``, ``"arm"`` or ``"riscv"``.

    An objdump ``file format`` line names the ISA outright. Otherwise the
    AArch64 register names x0-x30, w0-w30, v0-v31, sp, the ``b.<cond>``
    branches and the RISC-V register names vote. Returns None when the
    input carries no ISA signal.
    Fallback only: annotate_stream prefers asm_identity.isa_by_acceptance
    when llvm-mc runs.
    shortcut: a RISC-V listing that uses only xN names and sp votes arm,
    upgrade when a form pick on rv64 rows needs those listings split
    """
    excl_arm = excl_riscv = shared = 0
    for line in lines:
        name = _file_format_name(line)
        if name:
            name = name.lower()
            if "riscv" in name:
                return "riscv"
            return "arm" if "aarch64" in name or "arm" in name else "x86"
        parsed = parse_asm_line(line)
        if parsed.kind != LineKind.INSTRUCTION:
            continue
        # Strip objdump symbol annotations: "<x0+0x50>" names a target, not
        # a register (review finding 1).
        text = _drop_symbol_annotations(f"{parsed.mnemonic} {parsed.operands}")
        vote_arm, vote_riscv, vote_shared = _isa_votes(text)
        excl_arm += vote_arm + _bcond_hits(text)
        excl_riscv += vote_riscv
        shared += vote_shared
    if excl_arm or excl_riscv:
        return "arm" if excl_arm >= excl_riscv else "riscv"
    return "arm" if shared else None


def _line_isa(text: str) -> str | None:
    """Name the family one instruction line's own evidence shows.

    detect_isa's register and ``b.<cond>`` votes come first, then the
    strong operand votes ``_document_arch`` feeds byte identity. Returns
    None for a neutral line: its family is the stream's.
    """
    text = _drop_symbol_annotations(text)
    vote = detect_isa([text])
    if vote:
        return vote
    picked = _document_arch((text,), False, False)
    return ISA_FAMILY.get(picked[0]) if picked else None


def lookup(
    mnemonic: str, conn: sqlite3.Connection, isa: str | None = None
) -> list[InstructionRecord]:
    keep = _isa_family(isa)
    for cand in _lookup_variants(mnemonic):
        records = load_instructions_by_mnemonic_from_db(conn, cand)
        if keep is not None:
            records = [r for r in records if _isa_family(r.architecture) == keep]
        if records:
            return records
    return []


_SIZE_WORDS = frozenset({"byte", "word", "dword", "qword", "xmmword", "ymmword", "zmmword"})


def _has_size_ptr(text: str) -> bool:
    """True for a size keyword with a trailing "ptr" ("byte ptr [rdx]")."""
    n = len(text)
    i = 0
    while i + 3 <= n:
        if text[i : i + 3].lower() != "ptr":
            i += 1
            continue
        if i + 3 < n and (text[i + 3].isalnum() or text[i + 3] == "_"):
            i += 1
            continue
        j = i
        while j > 0 and text[j - 1].isspace():
            j -= 1
        if j == i:
            i += 1
            continue
        for word in _SIZE_WORDS:
            k = j - len(word)
            if (
                k >= 0
                and text[k:j].lower() == word
                and not (k > 0 and (text[k - 1].isalnum() or text[k - 1] == "_"))
            ):
                return True
        i += 1
    return False


def _x86_reg_class(name: str) -> str | None:
    """The x86 register class token of one spelling, or None.

    klass "mm" stays unclassified: the old regexes never listed mmx."""
    for klass, width, family in reg_rows(name):
        if family != "x86":
            continue
        if klass == "gpr":
            return f"R{width}"
        if klass == "vec":
            return {128: "XMM", 256: "YMM", 512: "ZMM"}[width]
        if klass == "k":
            return "K"
    return None


def _is_vec_shaped(name: str) -> bool:
    # shortcut: the old regexes classed table-less vector names like xmm99, the table answers "?" (approved change C2); upgrade if a form pick ever needs them classed
    return name[:3] in ("xmm", "ymm", "zmm") and name[3:].isdecimal()


# ---- Operand-shape parser for variant selection ----------------------------
#
# We split an operand string like ``%eax, %eax`` or ``(%rdi), %xmm0`` into
# typed slots so we can reject variants whose shape doesn't match (e.g. a
# memory-destination form when there's no memory operand in the input) and
# recognise zeroing idioms (``xor %eax, %eax``) by operand aliasing.


def _split_operands(operands: str) -> list[str]:
    """Split by commas that are outside parentheses/brackets."""
    parts: list[str] = []
    depth = 0
    buf: list[str] = []
    for ch in operands:
        if ch in "([":
            depth += 1
            buf.append(ch)
        elif ch in ")]":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch == "," and depth == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _one_source_register(operands: str) -> bool:
    """Whether the line names one register in both sources (``vpxor %xmm1, %xmm1, %xmm0``)."""
    parts = [part.split("{")[0].strip() for part in _split_operands(operands)]
    if len(parts) == 3:
        # The destination is last in AT&T and first in Intel syntax.
        parts = parts[:2] if "%" in operands else parts[1:]
    return len(parts) == 2 and parts[0] == parts[1]


# The catalog drops the register of an implicit operand. These are the read ones
# of each x86 mnemonic, in operand order. A mnemonic that is not here gets no name.
_IMPLICIT_READS = {
    **dict.fromkeys(("BLENDVPD", "BLENDVPS", "PBLENDVB", "SHA256RNDS2"), ("xmm0",)),
    "CBW": ("al",),
    "CWDE": ("ax",),
    "CDQE": ("eax",),
    "CWD": ("ax",),
    "CDQ": ("eax",),
    "CQO": ("rax",),
    "SAHF": ("ah",),
    **{
        name + suffix: (register,)
        for name in ("SCAS", "STOS")
        for suffix, register in zip("BWDQ", ("al", "ax", "eax", "rax"))
    },
    **{
        v + name + q: (f"{size}ax", f"{size}dx")
        for v in ("", "V")
        for name in ("PCMPESTRI", "PCMPESTRM")
        for q, size in (("", "e"), ("Q", "r"))
    },
}
# Here the register follows the width of the first operand: (accumulator, data).
_ACCUMULATOR = {"8": ("al",), "16": ("ax", "dx"), "32": ("eax", "edx"), "64": ("rax", "rdx")}


def _implicit_reads(record: InstructionRecord) -> dict[str, str]:
    """``{idx: register}`` of the implicit registers that the form reads."""
    reads = [
        str(op.get("idx"))
        for op in record.operand_details
        if op.get("suppressed") == "1" and op.get("type") == "reg" and op.get("r") == "1"
    ]
    mnemonic = record.mnemonic.removeprefix("LOCK ")
    names = _IMPLICIT_READS.get(mnemonic, ())
    tokens = _form_operand_tokens(record.form)
    width = tokens[0][1:].rstrip("LH") if tokens else ""  # "R8L" -> "8"
    if registers := _ACCUMULATOR.get(width):
        if mnemonic in ("CMPXCHG", "MUL", "IMUL"):
            names = registers[:1]
        elif mnemonic in ("DIV", "IDIV"):
            names = ("ax",) if width == "8" else registers
        elif mnemonic == "MULX":
            names = registers[1:]
    return dict(zip(reads, names)) if len(reads) == len(names) else {}


def _full_register(name: str) -> str:
    """One id for all widths of a register ("al", "eax" -> "a"; "ymm1" -> "v1")."""
    if name[:3] in ("xmm", "ymm", "zmm"):
        return "v" + name[3:]
    if name[:1] == "r" and name[1:2].isdecimal():
        return name.rstrip("bwd")
    if len(name) == 3 and name[0] in "er":
        name = name[1:]
    if name in ("sil", "dil", "bpl", "spl"):
        return name[:2]
    return name[0] if name[:1] in "abcd" and name[1:] in ("l", "h", "x") else name


def _takes_register(token: str, name: str) -> bool:
    """Whether the form token (``R8L``, ``XMM``, ``CL``) takes the register *name*."""
    if token in ("R8L", "R8H"):
        return _x86_reg_class(name) == "R8"
    if token in ("R16", "R32", "R64", "XMM", "YMM", "ZMM", "K"):
        return _x86_reg_class(name) == token
    if token in ("MM", "TMM"):
        return name.rstrip("01234567") == token.lower()
    return name.upper() == token


def _line_registers(record: InstructionRecord, operands: str) -> dict[str, str]:
    """``{idx: register}`` of one line, without the registers of its address.

    Empty when an operand of the line does not fit the form.
    """
    if (found := line_operands(record, operands)) is None:
        return {}
    names, address, _ = found
    return {idx: name for idx, name in names.items() if _full_register(name) not in address}


def line_operands(
    record: InstructionRecord, operands: str
) -> tuple[dict[str, str], set[str], dict[str, str]] | None:
    """``{idx: register}``, the registers of the address and ``{idx: text}`` of the memory operand.

    None when an operand of the line does not fit the form.
    """
    parts = _split_operands(operands)
    if "%" in operands:
        parts.reverse()  # AT&T lists the sources first.
    line: list[str] = []
    for part in parts:
        if base := strip_braces(part).strip():
            line.append(base)
        for group in part.split("{")[1:]:
            mask = group.partition("}")[0].strip().lstrip("%").casefold()
            if _x86_reg_class(mask) == "K":
                line.append(mask)
    explicit = [
        op
        for op in record.operand_details
        if op.get("suppressed") != "1" and op.get("type") != "flags"
    ]
    tokens = _form_operand_tokens(record.form)
    if explicit and explicit[-1].get("type") == "agen":
        tokens.append("")  # The form of `lea` does not name the address.
    names = _implicit_reads(record)
    # "pblendvb %xmm0, %xmm1, %xmm2" spells the implicit register.
    while len(line) > len(tokens) and line[-1].lstrip("%").casefold() in names.values():
        line.pop()
    if len(line) == len(tokens) - 1 and explicit[-1:] and explicit[-1].get("type") == "imm":
        # The name has the immediate: "vcmpltps" is "vcmpps $1".
        tokens.pop()
        explicit.pop()
    if not len(line) == len(tokens) == len(explicit):
        return None
    address: set[str] = set()
    memory: dict[str, str] = {}
    for op, token, text in zip(explicit, tokens, line):
        name = text.lstrip("%").casefold()
        kind = op.get("type")
        if kind == "reg" and _takes_register(token, name):
            names[str(op["idx"])] = name
        elif kind in ("mem", "agen") and not text.startswith("$") and not _x86_reg_class(name):
            words = "".join(char if char.isalnum() else " " for char in name).split()
            address |= {_full_register(word) for word in words if _x86_reg_class(word)}
            memory[str(op["idx"])] = name
        elif not (kind == "imm" and (text.startswith("$") or _is_number(text))):
            return None
    for op in record.operand_details:
        if op.get("type") == "flags":
            names[str(op["idx"])] = "flags"
    return names, address, memory


def _named_latencies(
    record: InstructionRecord,
    operands: str,
    headline: float,
    values: dict[str, float | None],
) -> dict[str, float]:
    """``{register: cycles}`` of the sources of the line that wait less than *headline*.

    A register in two sources takes the largest value. A value of None is
    unknown, and it hides its register.
    """
    names = _line_registers(record, operands)
    merged: dict[str, tuple[str, float | None]] = {}
    for idx, value in values.items():
        if not (name := names.get(idx)):
            continue
        key = _full_register(name)
        if key in merged:
            name, other = merged[key]
            value = None if value is None or other is None else max(value, other)
        merged[key] = name, value
    return {
        name: value
        for name, value in merged.values()
        if value is not None and _below(value, headline)
    }


def _imm_kind(value: int) -> str:
    """Immediate slot kind sized like the narrowest encoding that holds *value*."""
    if value == 0:
        return "I0"
    for bits in (8, 16, 32, 64):
        if -(1 << (bits - 1)) <= value < (1 << bits):
            return f"I{bits}"
    return "I64"


def _is_number(text: str) -> bool:
    """True for the literal ``-?0x<hex>`` or ``-?<digits>`` the scans matched."""
    body = text[1:] if text[:1] == "-" else text
    if body[:2] == "0x":
        body = body[2:]
        return bool(body) and all(char in string.hexdigits for char in body)
    return bool(body) and body.isdecimal()


def _is_symbol(text: str) -> bool:
    """True for ``[A-Za-z_.$]`` heads with ``\\w.$@`` tails (a plain symbol)."""
    head = text[:1]
    return (
        bool(head)
        and head.isascii()
        and (head.isalpha() or head in "_.$")
        and all(char.isalnum() or char in "_.$@" for char in text[1:])
    )


def _classify_operand(op: str) -> tuple[str, str | None]:
    """Return ``(kind, reg_name_lower)`` for one operand.

    ``kind`` is one of ``R8``/``R16``/``R32``/``R64``/``XMM``/``YMM``/
    ``ZMM``/``K``/``M``/``I0``/``I8``/``I16``/``I32``/``I64``/``I``/
    ``REL``/``?``. Immediate kinds carry the width the value needs.
    ``reg_name_lower`` is the lowercase register name when ``kind`` is a
    register class (for alias detection), else ``None``.
    """
    s = op.strip()
    if not s:
        return "?", None
    # objdump branch target: an address followed by a <symbol> annotation.
    lt = s.find("<")
    if lt > 0 and s.endswith(">") and ">" not in s[lt + 1 : -1]:
        k = lt
        while k > 0 and s[k - 1].isspace():
            k -= 1
        if k < lt and _is_number(s[:k]):
            return "REL", None
    # AT&T immediate: $... ; Intel immediate: bare number / 0x... / '$'-less literal
    if s.startswith("$") or _is_number(s):
        try:
            return _imm_kind(int(s.lstrip("$"), 0)), None
        except ValueError:
            return "I", None
    # AT&T memory: ``(%reg)``, ``disp(%reg,%idx,scale)``, or plain symbol
    # with a ``(...)`` section; Intel memory: ``[...]`` or explicit size ptr.
    if "(" in s or "[" in s or _has_size_ptr(s):
        return "M", None
    # Pure register?
    name = (s[1:] if s[:1] == "%" else s).casefold()
    tok = _x86_reg_class(name)
    if tok is not None or _is_vec_shaped(name):
        return tok or "?", name
    # Plain symbol (branch target) or unknown.
    if _is_symbol(s):
        return "REL", None
    return "?", None


def _operand_shape(operands: str) -> tuple[list[tuple[str, str | None]], bool]:
    """Parse *operands* into ``(kind, reg_name)`` slots and a "aliased" flag.

    ``aliased`` is true iff the expression has >= 2 register operands and
    they all refer to the same register (e.g. ``%eax, %eax`` or
    ``%ymm1, %ymm1, %ymm1``). This is the zeroing-idiom signal for
    xor/pxor/vpxor/vxorps/subtract-self families on modern x86.
    """
    if not operands:
        return [], False
    slots = [_classify_operand(p) for p in _split_operands(operands)]
    reg_names = [n for k, n in slots if n is not None and k not in ("M",)]
    aliased = len(reg_names) >= 2 and len(set(reg_names)) == 1
    return slots, aliased


def _form_operand_tokens(form_or_key: str) -> list[str]:
    """Extract the comma-separated operand tokens from a catalog form/key.

    For ``"XOR (R32, 0)"`` this returns ``["R32", "0"]``; for
    ``"RET_NEAR"`` returns ``[]``. Tokens are upper-cased.
    """
    s = str(form_or_key or "")
    tail = s.rstrip()
    if not tail or tail[-1] != ")":
        return []
    close = len(tail) - 1
    # The inner text starts at the first "(" after the last ")" before the
    # closing one, so no ")" splits it (the old group matched the same span).
    start = tail.find("(", tail.rfind(")", 0, close) + 1)
    if start < 0:
        return []
    inner = tail[start + 1 : close]
    return [t.strip().upper() for t in inner.split(",") if t.strip()]


def _is_broadcast_token(token: str) -> bool:
    """True for a form token with a ``_1toN`` tail (``M16_1to8``)."""
    start = len(token)
    while start > 0 and token[start - 1].isdecimal():
        start -= 1
    return start < len(token) and start >= 4 and token[start - 4 : start] == "_1TO"


def _token_matches_slot(form_tok: str, slot_kind: str) -> bool:
    """True when a catalog operand token matches a parsed input slot kind."""
    ft = form_tok.upper()
    sk = slot_kind.upper()
    if ft == sk:
        return True
    # Accumulator shorthand: AL/AX/EAX/RAX match Rn of same width.
    if ft in ("AL",) and sk == "R8":
        return True
    if ft in ("AX",) and sk == "R16":
        return True
    if ft in ("EAX",) and sk == "R32":
        return True
    if ft in ("RAX",) and sk == "R64":
        return True
    # R8h/R8l both map to R8.
    if ft in ("R8H", "R8L") and sk == "R8":
        return True
    # A plain R row takes a general register of any width.
    if ft == "R" and sk in ("R8", "R16", "R32", "R64"):
        return True
    # Mn forms: M32 matches a memory slot regardless of inferred width.
    if ft.startswith("M") and sk == "M":
        return True
    # Relative branch targets match the Rel8/Rel32 rows.
    if sk == "REL" and ft.startswith("REL"):
        return True
    # Immediate rows: a literal-0 row takes only a zero immediate, and an
    # In row takes an immediate whose value fits the encoding width.
    if sk == "I0":
        return ft == "0" or (ft.startswith("I") and ft[1:].isdigit())
    if sk.startswith("I"):
        if not (ft.startswith("I") and ft[1:].isdigit()):
            return False
        return sk == "I" or int(ft[1:]) >= int(sk[1:])
    return False


def _slot_token_score(form_tok: str, slot_kind: str) -> int:
    """Match strength for one form token against one input slot kind."""
    ft = form_tok.upper()
    sk = slot_kind.upper()
    if not _token_matches_slot(ft, sk):
        # Weak near-misses: a broadcast row wants a {1toN} annotation, and a
        # register can ride a memory row (mov r,r against MOV (M32, R32)).
        if sk == "M" and _is_broadcast_token(ft):
            return 2
        if sk.startswith("R") and ("M" + sk[1:]) == ft:
            return 2
        return 0
    score = 10
    if sk == "I0" and ft == "0":
        score += 2
    elif sk not in ("I", "I0") and ft.startswith("I") and int(ft[1:]) == int(sk[1:]):
        score += 2
    elif sk == "REL" and ft == "REL32":
        # The text carries no encoding width; the near jump is the common row.
        score += 2
    return score


def _operand_match_score(
    record: InstructionRecord,
    slots: list[tuple[str, str | None]],
    *,
    aliased: bool = False,
) -> int:
    """Score how well *record*'s form matches the parsed input *slots*.

    Exact operand-shape match dominates. Length mismatches, extra
    memory/immediate operands the input doesn't carry, etc. are penalised.
    When the input is an aliased-register zeroing idiom (e.g. ``xor
    %eax, %eax``) and the form's trailing operand is the literal ``0``,
    a strong bonus is applied so uops.info's zero-idiom rows
    (``XOR (R32, 0)``, ``VPXOR (YMM, YMM, YMM)`` etc.) win the tiebreak.
    """
    form_tokens = _form_operand_tokens(getattr(record, "key", "") or "")
    if not slots and not form_tokens:
        return 0
    if not slots:
        # Preserve a tiny signal so n-ary forms lose to zero-ary ones.
        return -len(form_tokens)

    score = 0
    matched_slots = 0
    for (kind, name), form_tok in zip(slots, form_tokens):
        # "TEST (AL, I8)" takes no other register than al.
        other = name and form_tok in ("AL", "AX", "EAX", "RAX") and name != form_tok.casefold()
        pair = 0 if other else _slot_token_score(form_tok, kind)
        score += pair
        if pair >= 10:
            matched_slots += 1

    # Penalise operand-count mismatch — heavily for extra slots in the form.
    len_delta = len(form_tokens) - len(slots)
    if len_delta > 0:
        score -= 20 * len_delta
    elif len_delta < 0:
        score -= 5 * (-len_delta)

    # If the form carries a memory operand but the input has none, reject
    # hard — this is what made "xor %eax,%eax" resolve to "XOR (M32, R32)".
    input_has_mem = any(k == "M" for k, _ in slots)
    form_has_mem = any(t.startswith("M") and t not in {"MM"} for t in form_tokens)
    if form_has_mem and not input_has_mem:
        score -= 50

    # Zero-idiom: aliased register operands, form's tail operand is 0.
    if aliased and form_tokens and form_tokens[-1] == "0":
        score += 30

    # Fully matched every slot is meaningful: small bonus on top.
    if matched_slots == len(slots) and matched_slots > 0:
        score += 5

    return score


# shortcut: the form pick answers only when byte identity has no row
# (schema-13 catalogs or missing tools); remove it at the schema-14 data
# release with simdref-llvm-mc on PyPI as a required dependency
def pick_record(
    records: list[InstructionRecord],
    *,
    arch: str | None = None,
    operands: str = "",
    isa: str | None = None,
) -> InstructionRecord | None:
    if not records:
        return None
    candidates = records
    keep = _isa_family(isa)
    if keep is not None:
        candidates = [r for r in records if _isa_family(r.architecture) == keep]
        if not candidates:
            return None
    if arch is not None:
        pinned = [r for r in candidates if arch in (r.arch_details or {})]
        if pinned:
            candidates = pinned

    slots, aliased = _operand_shape(operands)
    if "%" in operands or "$" in operands:
        # AT&T lists sources first; catalog form tokens are in Intel order.
        slots = list(reversed(slots))

    # A ZA tile operand names the SME tile rows only, and a line without one
    # never wants them (issue #65 M11): the rows share the mnemonic and
    # operand count with the plain SVE/NEON forms, so operand shape alone
    # picks a timed plain row where the ZA forms carry no timing. Same parity
    # rule as the "_1to" broadcast filter in asm_identity.
    za_pair = [
        record
        for record in candidates
        if key_names_za_tile(str(getattr(record, "key", "") or "")) == names_za_tile(operands)
    ]
    if za_pair:
        candidates = za_pair

    def score(rec: InstructionRecord) -> tuple[int, int, int, int]:
        measured = sum(
            1
            for d in (rec.arch_details or {}).values()
            if (d.get("source_kind") or "measured") == "measured"
        )
        op_score = _operand_match_score(rec, slots, aliased=aliased)
        # Operand match dominates; a plain row beats encoding-variant rows
        # (ADD_NF, MOV_8B, ...) on ties, then measurement coverage.
        head = str(getattr(rec, "key", "") or "").split("(", 1)[0]
        variant = 1 if "_" in head else 0
        return (op_score, -variant, measured, len(rec.arch_details or {}))

    return max(candidates, key=score)


def _record_takes_line(record: InstructionRecord, operands: str) -> bool:
    """Whether the record's key accepts the line's operand classes.

    Classes and accepts come from the catalog: the lsp line classifier and
    catkey's accept sets. A bare key constrains nothing, a literal key operand
    (the zero-idiom rows) constrains nothing, and an input the classifier
    gave no class constrains nothing. Register and memory classes ride each
    other here exactly like the form pick, so the only hard mismatch is an
    immediate input against a key operand that accepts no immediate: that
    pick is a foreign borrow, not an answer (a bare "1, 2, 3" never names a
    register-class row, issue #65 B2).
    """
    ops = operands_of_key(record.key)
    if not ops:
        return True
    _arch, classes, _reverse, _weak = _classify_line(operands, False)
    if "%" in operands or "$" in operands:
        # AT&T lists sources first and key operands are in Intel order, so
        # the classes flip to meet the key (the rule pick_record's slots
        # use). A sigil-less line keeps its order: Intel and ARM both name
        # the destination first, as the key does.
        classes = list(reversed(classes))
    immediates = [cls for cls in classes if cls in ("i", "lit0", "lit1")]
    if not immediates:
        return True
    if len(ops) != len(classes):
        return False
    for cls, op in zip(classes, ops):
        accept = form_accept(op)
        if (
            cls in ("i", "lit0", "lit1")
            and accept
            and accept not in LITERAL_ACCEPT
            and accept.isdisjoint(IMMEDIATE_ACCEPT)
        ):
            return False
    return True


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class PerfSummary:
    latency: float | None
    cpi: float | None
    n_archs: int
    source_kind: str  # "measured", "modeled", "mixed"
    archs_used: list[str] = field(default_factory=list)
    # The low ends, set when the values are a range.
    latency_min: float | None = None
    cpi_min: float | None = None
    # The archs of archs_used that gave the latency.
    latency_archs: list[str] = field(default_factory=list)


_AGG = {"avg": statistics.fmean, "median": statistics.median, "best": min, "worst": max}


def _per_arch_value(details: dict[str, Any], value_fn) -> float | None:
    for v in value_fn(details):
        try:
            # A "min-max" string keeps its first number so the float stays numeric.
            return float(str(v).split("-", 1)[0])
        except (TypeError, ValueError):
            continue
    return None


def _latency_for(
    details: dict[str, Any], operands: list[dict[str, Any]] | None = None
) -> list[str]:
    # One value per row: the largest latency over the read-operand pairs
    # (simdref#65), never the first listed pair.
    bounds = perf.latency_bounds(details, operands)
    if bounds is None:
        # No read-start pair has data (KMOVQ (M64, K)): keep the old first value.
        return perf.latency_cycle_values(details.get("latencies") or [])
    return [bounds[1]]


def arch_latency(record: InstructionRecord, arch: str) -> float | None:
    """Latency of the row of *arch*, with the write-only-start pairs skipped."""
    details = (record.arch_details or {}).get(arch) or {}
    return _per_arch_value(details, lambda d: _latency_for(d, record.operand_details))


def arch_latency_range(record: InstructionRecord, arch: str) -> tuple[float, float] | None:
    """``(low, high)`` when the row of *arch* stores a min-max latency range, else None."""
    details = (record.arch_details or {}).get(arch) or {}
    bounds = perf.latency_bounds(details, record.operand_details)
    if bounds is None or bounds[0] == bounds[1]:
        return None
    return float(bounds[0]), float(bounds[1])


def _fmt_split(register: float | None, store_forward: bool) -> str:
    if register is not None:
        return f" (reg {_fmt_num(register)}c)"
    return " (store forward)" if store_forward else ""


def fmt_arch_latency(record: InstructionRecord, arch: str, lat: float | None) -> str:
    """The latency text of a pinned row: ``MIN-MAXc`` for a stored range, else ``latc``.

    A memory form adds the register latency or names the store forward."""
    lat_range = arch_latency_range(record, arch)
    text = _fmt_num(lat) if lat_range is None else "-".join(map(_fmt_num, lat_range))
    return f"{text}c{_fmt_split(*_latency_split(record, arch))}"


def _latency_split(record: InstructionRecord, arch: str) -> tuple[float | None, bool]:
    return perf.latency_split((record.arch_details or {}).get(arch) or {}, record.operand_details)


def _has_memory(record: InstructionRecord) -> bool:
    return any(op.get("type") == "mem" for op in record.operand_details or [])


def _by_source(record: InstructionRecord, used: list[str]) -> list[dict[str, float | None]]:
    details = record.arch_details or {}
    return [perf.latency_by_source(details.get(c) or {}, record.operand_details) for c in used]


def _aggregate_split(
    record: InstructionRecord, summary: PerfSummary, mode: str
) -> tuple[float | None, bool]:
    """:func:`perf.latency_split` over the archs that gave the latency."""
    used = summary.latency_archs
    if not used or not _has_memory(record):
        return None, False
    forwards = [_latency_split(record, core)[1] for core in used]
    if any(forwards):
        return None, all(forwards)
    found = [values.values() for values in _by_source(record, used)]
    if not all(found) or any(None in values for values in found):
        return None, False
    register = _AGG[mode]([max(values) for values in found])
    return (register if _below(register, summary.latency) else None), False


def _source_latencies(
    record: InstructionRecord, used: list[str], mode: str
) -> dict[str, float | None]:
    """``{idx: cycles}`` of the sources that a row can name, over the archs *used*.

    None marks a source that an arch of *used* does not time exactly. A memory
    form names none when each arch gives all its register sources one value.
    """
    found = _by_source(record, used)
    if _has_memory(record) and (
        all(len(set(values.values())) < 2 for values in found)
        or any(_latency_split(record, core)[1] for core in used)
    ):
        return {}
    indices = sorted({idx for values in found for idx in values}, key=int)
    columns = {idx: [values.get(idx) for values in found] for idx in indices}
    return {idx: None if None in column else _AGG[mode](column) for idx, column in columns.items()}


def _cpi_bounds(
    details: dict[str, Any], iclass: str | None = None
) -> tuple[float, float] | tuple[None, None]:
    """``(low, high)`` of the first numeric CPI value, ``min-max`` or plain."""
    for value in perf._cpi_values(details, iclass):
        low, _, high = value.partition("-")
        if perf._is_numeric(low):
            return float(low), float(high or low)
    return None, None


def arch_cpi_range(record: InstructionRecord, arch: str) -> tuple[float, float] | None:
    """``(low, high)`` when the row of *arch* stores a min-max CPI range, else None."""
    details = (record.arch_details or {}).get(arch) or {}
    low, high = _cpi_bounds(details, perf.record_iclass(record))
    return None if low == high else (low, high)


def fmt_arch_cpi(record: InstructionRecord, arch: str, cpi: float | None) -> str:
    """The CPI text of a pinned row: ``MIN-MAX`` for a stored range, else *cpi*."""
    return "-".join(map(_fmt_num, arch_cpi_range(record, arch) or (cpi,)))


def aggregate_perf(
    record: InstructionRecord,
    *,
    mode: str = "avg",
    include_modeled: bool = False,
) -> PerfSummary:
    """Aggregate latency and CPI across ``record``'s measured microarches."""
    from simdref.perf_sources.merge import field_kind

    arch_details = record.arch_details or {}
    iclass = perf.record_iclass(record)

    Spans = list[tuple[float, float]]

    def collect(kinds: tuple[str, ...]) -> tuple[Spans, Spans, list[str], list[str]]:
        lats: Spans = []
        lat_archs: list[str] = []
        cpis: Spans = []
        archs: list[str] = []
        for core, details in arch_details.items():
            lat = arch_latency(record, core)
            cpi_low, cpi = _cpi_bounds(details, iclass)
            # Each value joins the bucket of its own source: a borrowed
            # latency counts as its donor's kind, never as the owner's.
            lat_ok = lat is not None and field_kind(details, "latencies") in kinds
            cpi_ok = cpi is not None and field_kind(details, "cpi") in kinds
            if not lat_ok and not cpi_ok:
                continue
            archs.append(core)
            if lat_ok:
                lat_range = arch_latency_range(record, core)
                lats.append((lat_range[0] if lat_range else lat, lat))
                lat_archs.append(core)
            if cpi_ok:
                cpis.append((cpi_low, cpi))
        return lats, cpis, archs, lat_archs

    lats, cpis, archs, lat_archs = collect(("measured",))
    source_kind = "measured"
    if not archs and include_modeled:
        lats, cpis, archs, lat_archs = collect(("modeled",))
        source_kind = "modeled"
    if not archs:
        # Last-ditch: anything at all.
        lats, cpis, archs, lat_archs = collect(("measured", "modeled"))
        source_kind = "mixed"

    def reduce(spans: Spans) -> tuple[float | None, float | None]:
        """``(low, high)`` by *mode*; low is None when both show the same."""
        if not spans:
            return None, None
        if mode not in _AGG:
            raise ValueError(f"unknown --agg mode: {mode}")
        low, high = (_AGG[mode](side) for side in zip(*spans))
        return (None if _fmt_num(low) == _fmt_num(high) else low), high

    latency_min, latency = reduce(lats)
    cpi_min, cpi = reduce(cpis)
    return PerfSummary(
        latency=latency,
        cpi=cpi,
        latency_min=latency_min,
        cpi_min=cpi_min,
        n_archs=len(archs),
        source_kind=source_kind,
        archs_used=archs,
        latency_archs=lat_archs,
    )


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------


def _fmt_num(x: float | None) -> str:
    if x is None:
        return "-"
    if float(x).is_integer():
        return f"{x:.1f}"
    return f"{x:.2f}"


def _below(value: float, headline: float) -> bool:
    """True when *value* is smaller than *headline* and prints as another number."""
    return value < headline and _fmt_num(value) != _fmt_num(headline)


def fmt_range(low: float | None, high: float | None) -> str:
    """``MIN-MAX`` when *low* is set, else *high*."""
    return _fmt_num(high) if low is None else f"{_fmt_num(low)}-{_fmt_num(high)}"


def arch_perf(record: InstructionRecord, arch: str) -> tuple[float | None, float | None, str]:
    """Return ``(latency, cpi, source_kind)`` for *arch* on *record*.

    Missing values are ``None``. ``source_kind`` labels the values with
    their own sources: each field's kind follows its ``<field>_source``
    donor when it has one, and the label names the owner plus every
    borrowed field (``"measured (owner uops.info, latency from
    instlatx64)"``). Rows that predate the provenance fields fall back to
    ``"measured"``.
    """
    from simdref.perf_sources.merge import slot_kind_label

    details = (record.arch_details or {}).get(arch) or {}
    iclass = perf.record_iclass(record)
    lat = arch_latency(record, arch)
    cpi = _cpi_bounds(details, iclass)[1]
    return lat, cpi, slot_kind_label(details)


def arch_perf_tag(
    arch: str, lat: float | None, cpi: float | None, kind: str, note: str = ""
) -> str:
    """Provenance label for a perf row pinned to *arch*.

    *note* (:func:`simdref.perf.branch_note`), else ``[missing:<arch>]``, when
    the catalog holds no latency and no CPI for *arch*, so an empty row never
    reads as "measured to cost nothing".
    """
    if lat is None and cpi is None:
        return f"[{note or f'missing:{arch}'}]"
    return f"[{arch}, {kind}{', ' + note if note else ''}]"


def _ports_for(details: dict[str, Any], iclass: str | None = None) -> str | None:
    # A harness-wide measurement loses its ports together with its CPI.
    if perf._measurement_is_harness_contaminated(iclass):
        return None
    measurement = details.get("measurement") or {}
    ports = measurement.get("ports") or measurement.get("TP_ports")
    if ports is None or ports == "-":
        return None
    return str(ports)


def _uops_for(
    details: dict[str, Any], arch: str, iclass: str | None = None
) -> tuple[int | None, bool | None]:
    """Return ``(uops, microcoded)`` for one core's measurement.

    Intel rows count microcode-sequencer uops in ``uops_MS``; a positive
    value marks the form microcoded. AMD rows carry no ``uops_MS``; their
    ``uops`` count is macro-ops, and AMD 57647 p.14 states "Instructions
    are marked as fastpath single (one macro op), fastpath double (two
    macro ops), or microcode (greater than two macro ops).", so over two
    macro-ops marks the form microcoded. Rows without the data omit the
    flag so the output never guesses. A harness-contaminated row loses
    both, the same as its ports.
    """
    if perf._measurement_is_harness_contaminated(iclass):
        return None, None

    def _int(value: Any) -> int | None:
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    measurement = details.get("measurement") or {}
    uops = _int(measurement.get("uops"))
    if arch.upper().startswith("ZEN"):
        # AMD 57647 p.14: "Instructions are marked as fastpath single (one macro op), fastpath double (two macro ops), or microcode (greater than two macro ops)."
        return uops, (None if uops is None else uops > 2)
    ms = _int(measurement.get("uops_MS"))
    return uops, (None if ms is None else ms > 0)


def collect_ports(
    record: InstructionRecord,
    *,
    arch: str | None,
    archs_used: list[str] | None,
) -> list[str] | None:
    """Gather distinct port-pressure strings for the contributing arches."""
    arch_details = record.arch_details or {}
    if arch is not None:
        keys: list[str] = [arch] if arch in arch_details else []
    elif archs_used:
        keys = archs_used
    else:
        keys = list(arch_details.keys())
    ports: list[str] = []
    iclass = perf.record_iclass(record)
    for core in keys:
        value = _ports_for(arch_details.get(core) or {}, iclass)
        if value and value not in ports:
            ports.append(value)
    return ports or None


def format_annotation(
    record: InstructionRecord,
    *,
    performance: bool,
    docs: bool,
    arch: str | None,
    agg: str,
    include_modeled: bool,
    perf_summary: PerfSummary | None = None,
    split: tuple[float | None, bool] | None = None,
) -> str:
    """Compose the comment fragment (without the leading ``# `` marker)."""
    parts: list[str] = []
    if docs and record.summary:
        parts.append(record.summary.strip())
    if performance:
        uops_frag = ""
        if arch is not None:
            lat, cpi, kind = arch_perf(record, arch)
            lat_text = fmt_arch_latency(record, arch, lat)
            cpi_text = fmt_arch_cpi(record, arch, cpi)
            tag = arch_perf_tag(arch, lat, cpi, kind, perf.branch_note(record, [arch]))
            uops_val, microcoded_val = _uops_for(
                (record.arch_details or {}).get(arch) or {}, arch, perf.record_iclass(record)
            )
            if uops_val is not None:
                uops_frag = f" uops={uops_val}"
                if microcoded_val:
                    uops_frag += " microcoded"
        else:
            summary = (
                perf_summary
                if perf_summary is not None
                else aggregate_perf(record, mode=agg, include_modeled=include_modeled)
            )
            note = perf.branch_note(record, summary.archs_used)
            if summary.n_archs == 0:
                tag = f"[{note or 'no data'}]"
            else:
                suffix = f", {note}" if note else ""
                tag = f"[{agg} of {summary.n_archs} archs, {summary.source_kind}{suffix}]"
            lat_text = f"{fmt_range(summary.latency_min, summary.latency)}c"
            lat_text += _fmt_split(*(split or _aggregate_split(record, summary, agg)))
            cpi_text = fmt_range(summary.cpi_min, summary.cpi)
        perf_frag = f"lat={lat_text} cpi={cpi_text}{uops_frag} {tag}"
        parts.append(perf_frag)
    return " | ".join(parts)


# ---------------------------------------------------------------------------
# Options & streaming
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class AnnotateOptions:
    performance: bool = True
    docs: bool = True
    arch: str | None = None
    isa: str = "auto"  # "x86" | "arm" | "riscv" | "auto"
    agg: str = "avg"
    include_modeled: bool = False
    block: bool = False  # otherwise inline
    unknown: str = "mark"  # "keep" | "drop" | "mark"
    fmt: str = "sa"  # "sa" | "md" | "json"
    track_positions: bool = False
    flow: bool = False  # JSON only: the latency of each operand pair of the line


# A generated suffix is only what the renderer itself emits: one of the
# fixed markers, or a perf row "<summary> | lat=<n>c[ (<path>)] cpi=<n>[ uops=<n>]
# <tag>". A looser shape test deletes foreign comments (round-2 review).
# The tag alternatives below are exactly what the renderer writes:
# "[no data]", "[<branch note>]", "[missing:<arch>]", "[<arch>, <kind>]" and
# "[<agg> of <n> archs, <kind>]"; the last two may end in the branch note.
# <arch> is a core-table name (cores.py), <kind> is slot_kind_label's
# measured|modeled|mixed with its optional "(<src>)" or "(owner <src>, <field>
# from <src>, ...)" suffix (merge.py:159-176), <agg> is one of the four
# CLI choices (cli.py:1269). A foreign [tag] with valid numbers stays
# (round-5 review).
_MARKER_GRAMMAR = re.compile(
    r"\?\?|\S+: no measured row|Instruction prefix \([^()]*\)\.|"
    + "|".join(sorted(map(re.escape, set(_ROWLESS.values()))))
)
_ARCH_IDS = "|".join(
    sorted({re.escape(alias) for core in cores.CANONICAL_CORES for alias in core.aliases})
)
_SRCS = "|".join(sorted(re.escape(s) for s in merge.SOURCE_PRIORITY))
_FIELD_LABELS = "|".join(re.escape(f) for f in merge._FIELD_LABELS.values())
_KIND = (
    rf"(?:measured|modeled|mixed)(?: \((?:{_SRCS})\)"
    rf"| \(owner (?:{_SRCS}), (?:{_FIELD_LABELS}) from (?:{_SRCS})"
    rf"(?:, (?:{_FIELD_LABELS}) from (?:{_SRCS}))*\))?"
)
_NOTES = "|".join(
    (perf.BRANCH_DEPENDS, perf.BRANCH_HANDLER, perf.BRANCH_PREDICTED, perf.BRANCH_RANGE)
)
_NOTE = rf"(?:, (?:{_NOTES}))?"
_TAG = (
    rf"(?:\[no data\]|\[(?:{_NOTES})\]|\[missing:(?:{_ARCH_IDS})\]"
    rf"|\[(?:{_ARCH_IDS}), {_KIND}{_NOTE}\]"
    rf"|\[(?:avg|median|best|worst) of [0-9]+ archs, {_KIND}{_NOTE}\])"
)
# "reg 3.0c", or a register of the line or "flags" with its latency.
_LATENCY_OF = r"(?:flags|[a-z]{1,3}[0-9]{0,2}[a-z]?) [0-9]+\.[0-9]{1,2}c"
_ROW_GRAMMAR = re.compile(
    rf"(?:.* \| )?lat=(?:-?[0-9]+\.[0-9]{{1,2}}(?:--?[0-9]+\.[0-9]{{1,2}})?|-)c"
    rf"(?: \((?:{_LATENCY_OF}(?:, {_LATENCY_OF})*|store forward)\))?"
    rf" cpi=(?:-?[0-9]+\.[0-9]{{1,2}}(?:-[0-9]+\.[0-9]{{1,2}})?|-)"
    rf"(?: uops=[0-9]+(?: microcoded)?)? {_TAG}"
)


def _row_shaped(text: str) -> bool:
    """Whether a comment segment is a generated row, not a foreign comment."""
    text = text.strip()
    return bool(_MARKER_GRAMMAR.fullmatch(text) or _ROW_GRAMMAR.fullmatch(text))


def _drop_rows(raw: str, known: Iterable[str] = ()) -> str:
    """Drop the trailing rows of an earlier run, keep a foreign comment (issue #76).

    A row is a generated text or one of the ``known`` texts. An A-B-A rerun
    then restores the first output byte for byte."""
    # shortcut: a comment that spells an exact marker, a full row with its
    # [tag], or the bare record summary reads as generated and is replaced;
    # upgrade if a report needs such comments kept
    while True:
        cut = max(raw.rfind("   # "), raw.rfind("   // "))
        tail = raw[cut + 3 :].lstrip("#/").strip()
        if cut < 0 or not (_row_shaped(tail) or (tail and tail in known)):
            return raw
        raw = raw[:cut]


def _row_fields(
    record: InstructionRecord, opts: AnnotateOptions
) -> tuple[dict[str, Any], tuple[float, dict[str, float | None]] | None]:
    """The JSON fields of a row, its annotation text among them.

    The second value is the headline latency and the source latencies, for a
    row that can name operands of the line.
    """
    # One aggregate per record: format_annotation and the fields below read
    # the same summary.
    summary = (
        aggregate_perf(record, mode=opts.agg, include_modeled=opts.include_modeled)
        if opts.arch is None
        else None
    )
    split = (
        _latency_split(record, opts.arch)
        if summary is None
        else _aggregate_split(record, summary, opts.agg)
    )
    annotation = format_annotation(
        record,
        performance=opts.performance,
        docs=opts.docs,
        arch=opts.arch,
        agg=opts.agg,
        include_modeled=opts.include_modeled,
        perf_summary=summary,
        split=split,
    )
    if opts.arch is not None:
        lat_val, cpi_val, _ = arch_perf(record, opts.arch)
        archs_used: list[str] = [opts.arch] if (opts.arch in (record.arch_details or {})) else []
    else:
        lat_val, cpi_val = summary.latency, summary.cpi
        archs_used = list(summary.archs_used)
    fields: dict[str, Any] = {
        "summary": record.summary,
        "annotation": annotation,
        "latency": lat_val,
        "cpi": cpi_val,
        "ports": collect_ports(record, arch=opts.arch, archs_used=archs_used),
    }
    if note := perf.branch_note(record, archs_used if opts.arch is None else [opts.arch]):
        fields["branch_cost"] = note
    if summary is not None:
        # "latency" and "cpi" keep the max, the same as the pinned row below.
        if summary.latency_min is not None:
            fields["latency_min"], fields["latency_max"] = summary.latency_min, summary.latency
        if summary.cpi_min is not None:
            fields["cpi_min"], fields["cpi_max"] = summary.cpi_min, summary.cpi
    if opts.arch is not None:
        lat_range = arch_latency_range(record, opts.arch)
        if lat_range is not None:
            # "latency" keeps the max; the stored min-max range rides beside it.
            fields["latency_min"], fields["latency_max"] = lat_range
        cpi_range = arch_cpi_range(record, opts.arch)
        if cpi_range is not None:
            fields["cpi_min"], fields["cpi_max"] = cpi_range
        # A single core is pinned, so its uop count is well defined. In the
        # aggregate case the count differs per core and both fields stay out.
        uops_val, microcoded_val = _uops_for(
            (record.arch_details or {}).get(opts.arch) or {},
            opts.arch,
            perf.record_iclass(record),
        )
        if uops_val is not None:
            fields["uops"] = uops_val
        if microcoded_val is not None:
            fields["microcoded"] = microcoded_val
    register, store_forward = split
    if register is not None:
        fields["latency_register"] = register
    if store_forward:
        fields["latency_store_forward"] = True
    named = None
    if opts.performance and record.architecture == "x86" and lat_val is not None:
        used = summary.latency_archs if summary is not None else [opts.arch]
        values = _source_latencies(record, used, opts.agg) if used else {}
        if any(value is not None and _below(value, lat_val) for value in values.values()):
            named = lat_val, values
    return fields, named


def _name_operands(fields: dict[str, Any], found: dict[str, float]) -> dict[str, Any]:
    """The fields of a row with *found* in the latency path of its text."""
    head, sep, tail = fields["annotation"].rpartition(" cpi=")
    if "latency_register" in fields:
        head = head.rpartition(" (reg ")[0]
    text = ", ".join(f"{name} {_fmt_num(value)}c" for name, value in found.items())
    return fields | {"annotation": f"{head} ({text}){sep}{tail}", "latency_operands": found}


def _annotate_instruction(
    parsed: AsmLine,
    opts: AnnotateOptions,
    conn: sqlite3.Connection,
    lookup_cache: dict[tuple[str, str | None], list[InstructionRecord]] | None = None,
    stats: dict[str, int] | None = None,
    identity_key: str | None = None,
    line_isa: str | None = None,
    line_number: int | None = None,
    identity_cache: dict[tuple[str, bool], tuple] | None = None,
    foreign: bool = False,
) -> tuple[str, str, dict[str, Any] | None]:
    """Return the text above the line, the text after it and an optional JSON record.

    An Arm row stands in a ``//`` comment: the AArch64 assembler reads a ``#``
    after the operands as an immediate.

    ``line_isa`` names the family the line's own evidence shows (a pinned
    ``--isa`` counts as one). None marks a neutral line in auto mode: the
    stream family answers first, then the family that holds rows. ``foreign``
    marks a line whose operands parse as no supported arch's operands
    (PPC, MIPS, ARM32), or an AArch64 line that llvm-mc rejects: no supported
    family's rows answer it (issue #65 B2/B6).
    """
    if stats is not None:
        stats["parsed"] = stats.get("parsed", 0) + 1
    mark = "//" if (line_isa or opts.isa) == "arm" else "#"
    token = parsed.mnemonic.lower()

    def text_row(summary: str) -> tuple[str, str, dict[str, Any]]:
        text_rec: dict[str, Any] = {
            "mnemonic": parsed.mnemonic,
            "known": True,
            "summary": summary,
            "annotation": summary,
        }
        if parsed.address is not None:
            text_rec["address"] = f"0x{parsed.address:x}"
        if parsed.source_file:
            text_rec["source_file"] = parsed.source_file
        if parsed.source_line is not None:
            text_rec["source_line"] = parsed.source_line
        text_rec["line"] = line_number
        text_rec["source"] = parsed.raw
        if stats is not None:
            stats["recognized"] = stats.get("recognized", 0) + 1
        return "", f"   {mark} {summary}", text_rec

    if not parsed.operands and (token in _LONE_PREFIX_TOKENS or _is_lone_rex(token)):
        # A lone x86 prefix assembles to its prefix byte and its row is the
        # prefix record: never a neighbour form and never a silent drop.
        return text_row(f"Instruction prefix ({token}).")
    if identity_key == NO_CATALOG_ROW:
        # Byte identity identified the form and the catalog has no row for
        # it (issue #49: uops.info carries no AVX reg-reg VMOVAPD/VMOVUPS):
        # report the miss by name, never guess a neighbour form below.
        if stats is not None:
            stats["no_row"] = stats.get("no_row", 0) + 1
        no_row: dict[str, Any] = {
            "mnemonic": parsed.mnemonic,
            "known": False,
            "no_measured_row": True,
        }
        if parsed.address is not None:
            no_row["address"] = f"0x{parsed.address:x}"
        if parsed.source_file:
            no_row["source_file"] = parsed.source_file
        if parsed.source_line is not None:
            no_row["source_line"] = parsed.source_line
        no_row["line"] = line_number
        no_row["source"] = parsed.raw
        return "", f"   {mark} {parsed.mnemonic}: no measured row", no_row
    # Byte identity wins over the form pick: the record is what the line
    # assembles to, and an empty row keeps the old pick unchanged. The perf
    # input repeats a few hundred keys over thousands of lines, so the row is
    # loaded and formatted once per key within one stream.
    same_register = _one_source_register(parsed.operands)
    cache_key = (identity_key, same_register) if identity_key else None
    record, fields, named = (identity_cache or {}).get(cache_key, (None, None, None))
    if record is None and identity_key:
        record = load_instruction_from_db(conn, identity_key)
    if record is not None:
        if stats is not None:
            stats["recognized"] = stats.get("recognized", 0) + 1
    else:
        isa = line_isa or opts.isa
        pick_isa = isa
        if foreign:
            records = []
        elif lookup_cache is not None:
            records = lookup_cache.get((parsed.mnemonic, isa))
            if records is None:
                # Module-level call (not a captured reference) so tests can
                # keep monkeypatching ``annotate.lookup`` with a fake.
                records = lookup(parsed.mnemonic, conn, isa=isa)
                lookup_cache[(parsed.mnemonic, isa)] = records
        else:
            records = lookup(parsed.mnemonic, conn, isa=isa)
        if not records and line_isa is None and not foreign:
            # A neutral line whose stream family holds no rows gets the rows
            # of the family that has them (issue #57 batch: jnle, bare b).
            # A foreign line borrows nothing (issue #65 B2/B6).
            pick_isa = None
            records = lookup(parsed.mnemonic, conn, isa=None)
            if lookup_cache is not None:
                lookup_cache[(parsed.mnemonic, None)] = records
        record = pick_record(records, arch=opts.arch, operands=parsed.operands, isa=pick_isa)
        if record is not None and not _record_takes_line(record, parsed.operands):
            # The key does not take the line's operand classes: a foreign
            # borrow, not an answer (issue #65 B2).
            record = None
        if stats is not None and record is not None:
            stats["recognized"] = stats.get("recognized", 0) + 1

    if record is None:
        if rowless := _ROWLESS.get((line_isa or opts.isa, token)):
            return text_row(rowless)
        if opts.unknown == "drop":
            return "", "", None
        if opts.unknown == "mark":
            unknown_rec: dict[str, Any] = {
                "mnemonic": parsed.mnemonic,
                "known": False,
            }
            if parsed.address is not None:
                unknown_rec["address"] = f"0x{parsed.address:x}"
            if parsed.source_file:
                unknown_rec["source_file"] = parsed.source_file
            if parsed.source_line is not None:
                unknown_rec["source_line"] = parsed.source_line
            unknown_rec["line"] = line_number
            unknown_rec["source"] = parsed.raw
            return "", f"   {mark} ??", unknown_rec
        return "", "", None

    if not (opts.performance or opts.docs):
        return "", "", None

    if fields is None:
        if same_register:
            details = record.arch_details or {}
            same = {core: perf.same_register_details(row) for core, row in details.items()}
            record = replace(record, arch_details=same)
        fields, named = _row_fields(record, opts)
        if cache_key and identity_cache is not None:
            identity_cache[cache_key] = (record, fields, named)
    if named and (found := _named_latencies(record, parsed.operands, *named)):
        fields = _name_operands(fields, found)
    annotation = fields["annotation"]

    json_record: dict[str, Any] = {"mnemonic": parsed.mnemonic, "known": True, **fields}
    if parsed.address is not None:
        json_record["address"] = f"0x{parsed.address:x}"
    if parsed.source_file:
        json_record["source_file"] = parsed.source_file
    if parsed.source_line is not None:
        json_record["source_line"] = parsed.source_line
    json_record["line"] = line_number
    json_record["source"] = parsed.raw
    json_record["architecture"] = record.architecture
    json_record["isa"] = record.isa
    if opts.flow:
        from simdref import loops

        details = record.arch_details.get(opts.arch) or {}
        measurement = details.get("measurement") or {}
        json_record["text"] = f"{parsed.mnemonic} {parsed.operands}".strip()
        json_record["flow"] = loops.flow(record, parsed.operands, details)
        json_record["divider"] = bool(measurement.get("div_cycles"))
        json_record["slots"] = int(measurement.get("uops_retire_slots") or 1)
        if "macro_fusible" in measurement:
            json_record["macro_fusible"] = True

    if not annotation:
        # An identified row keeps its record without text; the line stays
        # bare, no dangling "# " marker.
        return "", "", json_record
    if opts.block:
        return f"{parsed.indent}{mark} {annotation}\n", "", json_record
    return "", f"   {mark} {annotation}", json_record


def annotate_stream(
    lines: Iterable[str],
    *,
    opts: AnnotateOptions,
    conn: sqlite3.Connection,
    stats: dict[str, int] | None = None,
) -> Iterator[str]:
    """Yield annotated lines for each input line (newline-terminated).

    ``stats`` (optional) accumulates parse/recognition counters — keys
    ``parsed``, ``recognized``, ``content`` — so callers can warn when the
    input format was not understood (e.g. 0 of N instruction lines found).
    """
    json_records: list[dict[str, Any]] = []
    collecting_json = opts.fmt == "json"
    pending_src_file: str | None = None
    pending_src_line: int | None = None
    lookup_cache: dict[tuple[str, str | None], list[InstructionRecord]] = {}
    identity_cache: dict[tuple[str, bool], tuple] = {}
    arch_out: list[str] = []

    stripped = [line.rstrip("\n") for line in lines]
    listing = _objdump_records(stripped)
    records = listing or _listing_records(stripped)
    in_listing = opts.track_positions or bool(listing)
    # A ";" ends a statement in GNU syntax and starts a comment in NASM, MASM
    # and Apple arm64 files, which also have lines that start with it.
    semicolon_is_comment = any(line.lstrip()[:1] == ";" for line in stripped)
    # Byte identity per statement; a key is (line index, statement number).
    # llvm-mc sees the raw instruction text after the objdump address and byte
    # columns, the <sym> suffix and the comment are stripped: llvm-mc rejects
    # the "#" rows that an earlier run wrote on an AArch64 line.
    statements: dict[tuple[int, int], AsmLine] = {}
    items: list[tuple[tuple[int, int], str]] = []
    byte_columns: list[str | None] = []
    unproven: set[tuple[int, int]] = set()
    for index, line in enumerate(stripped):
        obj = records.get(index)
        parsed = _asm_line(line, obj, in_listing)
        if parsed.kind == LineKind.INSTRUCTION and obj is not None:
            texts = [split_comment(obj[2])[0]]
        elif in_listing or obj is not None or line.lstrip().startswith(("#", "//", ";")):
            continue
        else:
            texts = _statements(line)[: 1 if semicolon_is_comment else None]
        for number, text in enumerate(texts):
            key = (index, number)
            statement = parsed if obj is not None else _asm_line(text, None, False)
            if statement.kind != LineKind.INSTRUCTION:
                continue
            if number or parsed.kind != LineKind.INSTRUCTION:
                # The text after a ";" or a label can be a comment or C code:
                # it is an instruction only when an assembler accepts it.
                unproven.add(key)
            statement.raw = line  # the JSON record shows the whole line
            statement.indent = line[: -len(line.lstrip())]
            statements[key] = statement
            # llvm-mc reads UTF-8: a byte of another encoding becomes "?"
            text = _drop_symbol_target(text).strip().encode("utf-8", "replace").decode()
            items.append((key, text))
            byte_columns.append(obj[3] if obj is not None else None)
    identity = {
        index: key
        for (index, _text), key in zip(
            items,
            identity_keys(
                [text for _index, text in items],
                None,
                conn,
                arch_out=arch_out,
                byte_columns=byte_columns,
            ),
        )
        if key
    }
    families, majority = isa_by_acceptance([text for _index, text in items])
    for (key, _text), family in zip(items, families):
        if key in unproven and family == "":
            del statements[key]
    groups: dict[int, list[tuple[tuple[int, int], AsmLine]]] = {}
    for key, statement in statements.items():
        groups.setdefault(key[0], []).append((key, statement))
    # A line that no assembler accepts names no form.
    # shortcut: a Mach-O "@PAGE" line keeps the mnemonic pick, spell it the ELF way if names matter
    rejected = {
        index for (index, text), family in zip(items, families) if family == "" and "@" not in text
    }
    auto_isa = opts.isa not in ("x86", "arm", "riscv")
    line_family: dict[int, str] = {}
    foreign: set[int] = set()
    if auto_isa:
        # Assembler acceptance decides each line's family: one llvm-mc run
        # per candidate triple. The register vote below is the fallback when
        # llvm-mc is missing or a line no triple accepts.
        line_family = {index: family for (index, _text), family in zip(items, families) if family}
        # The line's own parse names foreign architectures (PPC/MIPS/ARM32):
        # those lines borrow no rows from a supported family (issue #65 B2/B6).
        foreign = {
            index for index, parsed in statements.items() if _foreign_operands(parsed.operands)
        }
        # auto: the acceptance majority names the ISA, then the input
        # signals, then the document arch from _document_arch; x86 stays
        # the guess when all stay silent.
        opts.isa = majority or detect_isa(stripped) or (arch_out[0] if arch_out else None) or "x86"

    previous = ""
    for index, line in enumerate(stripped):
        group = groups.get(index)
        if opts.track_positions:
            if group:
                group[0][1].source_file = pending_src_file
                group[0][1].source_line = pending_src_line
            else:
                # `-S` source interleave: objdump injects "file:line" marker
                # lines immediately before the block they describe. Only
                # non-instruction lines reach the (pricier) marker scan.
                src = _objdump_source_marker(line)
                if src:
                    pending_src_file, pending_src_line = src
                    if not collecting_json:
                        yield line + "\n"
                    continue
        text = line.strip()
        if stats is not None and text and not text.startswith((".", "#", "//")):
            # "content" = anything that is not blank, an assembler directive,
            # or a real comment — i.e. instructions, labels, and unrecognised
            # lines the parser rejected (so "recognised 0/N" can warn).
            stats["content"] = stats.get("content", 0) + 1
        if not group:
            # The block comment of an earlier run gives way to the new one.
            old_row = text.startswith(("#", "//")) and _ROW_GRAMMAR.fullmatch(text.strip("#/ "))
            if not collecting_json and not old_row:
                previous += line + "\n"
                yield line + "\n"
            continue
        above = after = ""
        known: list[str] = []
        for key, parsed in group:
            line_isa = opts.isa
            if auto_isa:
                # A pin forces one family; auto mode splits the batch per line,
                # the assembler verdict first and the register vote as fallback.
                line_isa = line_family.get(key) or _line_isa(f"{parsed.mnemonic} {parsed.operands}")
            no_form = foreign if line_isa is None else rejected if line_isa == "arm" else ()
            row_above, row_after, record = _annotate_instruction(
                parsed,
                opts,
                conn,
                lookup_cache,
                stats,
                identity_key=identity.get(key),
                line_isa=line_isa,
                line_number=index + 1,
                identity_cache=identity_cache,
                foreign=key in no_form,
            )
            above += row_above
            after += row_after
            if record is not None:
                known += [str(record.get(name) or "").strip() for name in ("annotation", "summary")]
                if collecting_json:
                    json_records.append(record)
        if not collecting_json:
            if previous.endswith(above):
                above = ""  # an earlier run wrote the same summaries there
            yield f"{above}{_drop_rows(line, known)}{after}\n"
            previous = ""

    if collecting_json:
        yield json.dumps(json_records, indent=2) + "\n"
