#!/usr/bin/env python3
"""Write src/simdref/wikipedia_x86.json from saved wikitext of the Wikipedia x86 lists.

Usage: extract_wikipedia_x86.py DIR, where DIR holds one ``<title>.wiki`` file per article
at the revision in ARTICLES. The build reads only the JSON file.
"""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path

OUTPUT = Path(__file__).resolve().parents[1] / "src" / "simdref" / "wikipedia_x86.json"
LICENSE = (
    "The texts in this file are from English Wikipedia, by the editors of the named article "
    "revisions. They are licensed under CC-BY-SA-4.0, "
    "https://creativecommons.org/licenses/by-sa/4.0/ , not under the licence of this "
    "repository. Changes: table cells are joined and the wiki markup is removed."
)
DISCONTINUED = "List of discontinued x86 instructions"
ARTICLES = {
    DISCONTINUED: 1393997677,
    "List of x86 instructions": 1394004673,
    "List of x86 cryptographic instructions": 1393985051,
    "List of x86 virtualization instructions": 1371764487,
}
_THREEDNOW = ("Instruction", "Opcode", "Instruction description")
_XOP = "Instruction mnemonics", "Opcode", "W=1 swap allowed", "L=1 (256b) allowed"
# (article, header of the table, mnemonic column, text columns, operation column)
TABLES = (
    (DISCONTINUED, (*_THREEDNOW, "Instruction description"), 0, (2,), None),
    (DISCONTINUED, _THREEDNOW, 0, (2,), None),
    (DISCONTINUED, ("Instruction description", "Instruction description", *_XOP), 2, (0, 1), None),
    (DISCONTINUED, ("Instruction description", *_XOP), 1, (0,), None),
    (DISCONTINUED, ("Instruction", "Opcode", "Meaning", "Notes"), 0, (2,), None),
    (DISCONTINUED, ("Instruction", "Opcode", "Description", "Equivalent C expression"), 0, (2,), 3),
    (
        "List of x86 instructions",
        ("Instruction Set Extension", "Instruction mnemonics", "Opcode")
        + ("Instruction description", "Ring", "Added in"),
        1,
        (3,),
        None,
    ),
    (
        "List of x86 cryptographic instructions",
        ("PadLock subset", "Instruction mnemonics", "Encoding", "Description", "Added in"),
        1,
        (3,),
        None,
    ),
    (
        "List of x86 virtualization instructions",
        ("Instruction", "Opcode", "Instruction Description", "Used by", "Added in"),
        0,
        (2,),
        None,
    ),
)
_FMA4 = [
    f"VF{op}{kind}"
    for op in ("MADD", "MSUB", "NMADD", "NMSUB")
    for kind in ("PD", "PS", "SD", "SS")
] + ["VFMADDSUBPD", "VFMADDSUBPS", "VFMSUBADDPD", "VFMSUBADDPS"]
WANTED = {
    DISCONTINUED: _FMA4
    + """FEMMS PAVGUSB PF2ID PF2IW PFACC PFADD PFCMPEQ PFCMPGE PFCMPGT PFMAX PFMIN PFMUL PFNACC
    PFPNACC PFRCP PFRCPIT1 PFRCPIT2 PFRSQIT1 PFRSQRT PFSUB PFSUBR PI2FD PI2FW PMULHRW PSWAPD
    VFRCZPD VFRCZPS VFRCZSD VFRCZSS VPCMOV VPCOMB VPCOMD VPCOMQ VPCOMW VPCOMUB VPCOMUD VPCOMUQ
    VPCOMUW VPERMIL2PD VPERMIL2PS VPHADDBD VPHADDBQ VPHADDBW VPHADDDQ VPHADDUBD VPHADDUBQ
    VPHADDUBW VPHADDUDQ VPHADDUWD VPHADDUWQ VPHADDWD VPHADDWQ VPHSUBBW VPHSUBDQ VPHSUBWD VPMACSDD
    VPMACSDQH VPMACSDQL VPMACSSDD VPMACSSDQH VPMACSSDQL VPMACSSWD VPMACSSWW VPMACSWD VPMACSWW
    VPMADCSSWD VPMADCSWD VPPERM VPROTB VPROTD VPROTQ VPROTW VPSHAB VPSHAD VPSHAQ VPSHAW VPSHLB
    VPSHLD VPSHLQ VPSHLW BLCFILL BLCI BLCIC BLCMSK BLCS BLSFILL BLSIC T1MSKC TZMSK""".split(),
    # INVLPGB is not here: the article says that ECX holds the number of pages. Linux
    # (arch/x86/include/asm/tlb.h) says that it holds the number of pages after the first.
    "List of x86 instructions": ["MCOMMIT", "TLBSYNC", "PREFETCH"],
    "List of x86 cryptographic instructions": (
        "XSTORE XSHA1 XSHA256 XCRYPTECB XCRYPTCBC XCRYPTCFB XCRYPTOFB XCRYPTCTR".split()
    ),
    "List of x86 virtualization instructions": (
        "CLGI INVLPGA SKINIT STGI VMLOAD VMMCALL VMRUN VMSAVE PSMASH PVALIDATE RMPADJUST "
        "RMPUPDATE".split()
    ),
}
_TAGS = ("code", "br", "pre", "syntaxhighlight", "p", "ul", "li", "span", "sup", "sub")


def _cut(text: str, start: str, end: str) -> str:
    """The text without each block from ``start`` to ``end``."""
    head, found, tail = text.partition(start)
    while found:
        _, closed, tail = tail.partition(end)
        if not closed:
            raise ValueError(f"{start} without {end}")
        more, found, tail = tail.partition(start)
        head += more
    return head


def _drop_refs(text: str) -> str:
    parts = text.split("<ref")
    out = parts[0]
    for part in parts[1:]:
        tag, _, rest = part.partition(">")
        out += rest if tag.endswith("/") else rest.partition("</ref>")[2]
    return out


def _expand_templates(text: str) -> str:
    """Keep the argument of the layout templates and drop the others, innermost first."""
    end = text.find("}}")
    while end >= 0:
        start = text.rfind("{{", 0, end)
        if start < 0:
            end = text.find("}}", end + 2)
            continue
        name, _, argument = text[start + 2 : end].partition("|")
        keep = argument.removeprefix("1=") if name.strip() in ("nowrap", "mono") else ""
        text = text[:start] + keep + text[end + 2 :]
        end = text.find("}}")
    # The articles leave some layout templates open.
    return text.replace("{{nowrap|1=", "").replace("{{nowrap|", "")


def _drop_links(text: str) -> str:
    parts = text.split("[[")
    out = parts[0]
    for part in parts[1:]:
        link, _, rest = part.partition("]]")
        out += link.rpartition("|")[2] + rest
    return out


def _clean(text: str) -> str:
    parts = text.replace("<br />", "\n").replace("<br/>", "\n").replace("<br>", "\n").split("<")
    out = parts[0]
    for part in parts[1:]:
        tag, closed, rest = part.partition(">")
        words = tag.strip("/").split()
        out += rest if closed and words and words[0] in _TAGS else "<" + part
    out = html.unescape(out).replace("'''", "").replace("''", "")
    lines = [" ".join(line.split()) for line in out.split("\n")]
    return "\n".join(line for line in lines if line)


def _cell(raw: str) -> tuple[int, int, str]:
    """Row span, column span and content of one cell."""
    attributes, bar, content = raw.partition("|")
    if not bar or "<" in attributes:
        attributes, content = "", raw
        if raw.strip().startswith(("rowspan", "colspan")):
            attributes, content = raw, ""
    spans = {"rowspan": 1, "colspan": 1}
    for word in attributes.split():
        key, _, value = word.partition("=")
        if key in spans:
            spans[key] = int(value.strip('"'))
    return spans["rowspan"], spans["colspan"], content.strip()


def parse_tables(wikitext: str) -> list[list[list[str]]]:
    """Each table as rows of cells; a spanned cell repeats in each place it covers."""
    text = _cut(_cut(wikitext, "<!--", "-->"), "<math>", "</math>")
    text = _drop_links(_expand_templates(_drop_refs(text)))
    tables = []
    for block in text.split("\n{|")[1:]:
        rows: list[list[str]] = [[]]
        for line in block.split("\n|}")[0].split("\n")[1:]:
            if line.startswith("|-"):
                rows.append([])
            elif line.startswith(("|", "!")) and not line.startswith("|+"):
                rows[-1] += line[1:].replace("!!", "||").split("||")
            elif rows[-1]:
                rows[-1][-1] += "\n" + line
        grid: list[list[str]] = []
        spanned: dict[int, tuple[int, str]] = {}
        for row in filter(None, rows):
            cells = [_cell(raw) for raw in row]
            out: list[str] = []
            while cells or any(column >= len(out) for column in spanned):
                column = len(out)
                if column in spanned:
                    left, content = spanned.pop(column)
                    if left > 1:
                        spanned[column] = (left - 1, content)
                    out.append(content)
                    continue
                if not cells:
                    out.append("")
                    continue
                rowspan, colspan, content = cells.pop(0)
                for _ in range(colspan):
                    if rowspan > 1:
                        spanned[len(out)] = (rowspan - 1, content)
                    out.append(content)
            grid.append(out)
        tables.append(grid)
    return tables


def _names(cell: str) -> list[str]:
    """Mnemonics of a cell such as "REP XCRYPT-ECB" or "PFADD mm1,mm2/m64"."""
    names = []
    for piece in _clean(cell).replace("\n", ",").split(","):
        words = [w for w in piece.split() if w != "REP"]
        if words:
            names.append(words[0].replace("-", ""))
    return names


def _split_operation(cell: str) -> tuple[str, str]:
    """Prose and the formula block at the end of a description cell."""
    for mark in ("<pre>", "<syntaxhighlight", "<br/><code>"):
        head, found, tail = cell.partition(mark)
        if found:
            return head, mark + tail
    return cell, ""


def extract(texts: dict[str, str]) -> list[dict[str, object]]:
    found: dict[str, dict[str, object]] = {}
    for article, header, name_column, text_columns, operation_column in TABLES:
        matches = [
            t
            for t in parse_tables(texts[article])
            if t and tuple(" ".join(_clean(c).split()) for c in t[0]) == header
        ]
        if not matches:
            raise ValueError(f"{article}: no table with the header {header}")
        for table in matches:
            for row in table[1:]:
                if len(row) != len(header):
                    continue
                for name in _names(row[name_column]):
                    if name not in WANTED[article]:
                        continue
                    cells = list(dict.fromkeys(row[c] for c in text_columns))
                    prose, formula = _split_operation(cells[0])
                    text = _clean(prose)
                    if len(cells) > 1:
                        text += f"\nVariant: {_clean(cells[1])}"
                    if operation_column is not None:
                        formula = row[operation_column]
                    entry = {
                        "mnemonic": name,
                        "text": text,
                        "operation": _clean(formula),
                        "article": article,
                        "revision": ARTICLES[article],
                    }
                    if not text or found.setdefault(name, entry) != entry:
                        raise ValueError(f"{article}: {name} has no text or two texts")
    missing = sorted({n for names in WANTED.values() for n in names} - found.keys())
    if missing:
        raise ValueError(f"no row for {missing}")
    return [found[name] for name in sorted(found)]


def main() -> None:
    source = Path(sys.argv[1])
    texts = {
        title: (source / f"{title.replace(' ', '_')}.wiki").read_text(encoding="utf-8")
        for title in ARTICLES
    }
    rows = extract(texts)
    table = {"license": LICENSE, "rows": rows}
    OUTPUT.write_text(json.dumps(table, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(rows)} rows in {OUTPUT}")


if __name__ == "__main__":
    main()
