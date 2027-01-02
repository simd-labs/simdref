"""Per-instruction text from the AsciiDoc of the RISC-V ISA manual (CC BY 4.0).

Two shapes give text. A section headed ``insn:<mnemonic>[]`` has Synopsis,
Description and Sail Operation of that instruction. A section of the vector
chapter has prose and a listing with one assembly line for each instruction.
"""

from __future__ import annotations

import html
from pathlib import Path

PROJECT_URL = "https://github.com/riscv/riscv-isa-manual"
SOURCE_DIR = "src/unpriv"
VECTOR_FILE = "vector-common.adoc"

# The first operand of a definition line. Example code names numbered registers.
_GENERIC_OPERANDS = ("vd", "vs3", "rd", "fd", "xd")
# Scalar instructions that the prose of one section defines, without ``insn:`` headings.
_PROSE_SECTIONS = {
    "Load-Immediate Instructions": ("fli.s", "fli.h"),
    "Minimum and Maximum Instructions": ("fminm.s", "fmaxm.s", "fminm.h", "fmaxm.h"),
    "Round-to-Integer Instructions": ("fround.h", "froundnx.s", "froundnx.h"),
    "Comparison Instructions": ("fleq.h", "fltq.h"),
    "Landing Pad Instruction": ("lpad",),
    "Read ssp into a Register": ("ssrdp",),
    "Atomic Swap from a Shadow Stack Location": ("ssamoswap.w", "ssamoswap.d"),
}
_LABELS = ("Synopsis::", "Description::", "Operation::")
_ATTRIBUTES = (
    ("{le}", "\u2264"),
    ("{ge}", "\u2265"),
    ("{ne}", "\u2260"),
    ("{times}", "\u00d7"),
    ("{nbsp}", " "),
    ("{cpp}", "C++"),
    ("{inf}", "\u221e"),
    ("{approx}", "\u2248"),
    ("{endash}", "\u2013"),
    ("{interpunct}", "\u00b7"),
    ("pass:[", "["),
    ("&#124;", "|"),
    ("__x__", "x"),
    ("\\|", "|"),
    ('"`', '"'),
    ('`"', '"'),
    ("'`", "'"),
    ("`'", "'"),
)


def _drop_anchored(text: str) -> str:
    """``[#id]#text#`` becomes ``text``."""
    while (start := text.find("[#")) >= 0:
        opened = text.find("]#", start)
        if opened < 0:
            break
        close = text.find("#", opened + 2)
        while close >= 0 and text[close + 1 : close + 2].isalnum():
            close = text.find("#", close + 1)
        if close < 0:
            break
        text = text[:start] + text[opened + 2 : close] + text[close + 1 :]
    return text


def _macro(text: str, prefix: str, render) -> str:
    """Replace each ``<prefix>name[args]`` with ``render(name, args)``."""
    out, pos = [], 0
    while (start := text.find(prefix, pos)) >= 0:
        opened = text.find("[", start)
        close = text.find("]", opened + 1)
        # ``csr::[field]`` and ``csr:name[]`` both occur.
        name = text[start + len(prefix) : opened].strip(":")
        if opened < 0 or close < 0 or " " in name:
            out.append(text[pos : start + len(prefix)])
            pos = start + len(prefix)
            continue
        out.append(text[pos:start] + render(name, text[opened + 1 : close]))
        pos = close + 1
    out.append(text[pos:])
    return "".join(out)


def _cross_references(text: str, titles: dict[str, str]) -> str:
    out, pos = [], 0
    while (start := text.find("<<", pos)) >= 0:
        close = text.find(">>", start)
        if close < 0:
            break
        anchor, _, label = text[start + 2 : close].partition(",")
        out.append(text[pos:start] + (label.strip() or titles.get(anchor, anchor)))
        pos = close + 2
    out.append(text[pos:])
    return "".join(out)


def _scripts(text: str) -> str:
    """``x^128^`` becomes ``x^128`` and ``Y~i~`` becomes ``Y_i``."""
    for mark, plain in (("^", "^"), ("~", "_")):
        parts = text.split(mark)
        if len(parts) % 2 and not any(" " in part for part in parts[1::2]):
            text = "".join(part if i % 2 == 0 else plain + part for i, part in enumerate(parts))
    return text


def _inline(text: str, titles: dict[str, str]) -> str:
    text = _drop_anchored(text)
    text = _macro(text, "insn:", lambda name, args: f"{name} {args}".strip())
    text = _macro(text, "csr:", lambda name, args: name or args)
    text = _macro(text, "extlink:", lambda name, args: name.capitalize())
    text = _macro(text, "ext:", lambda name, args: name.capitalize())
    text = _macro(text, "footnote:", lambda name, args: "")
    text = _cross_references(text, titles)
    for old, new in _ATTRIBUTES:
        text = text.replace(old, new)
    return _scripts(html.unescape(text.replace("`", ""))).strip()


def unemphasize(text: str) -> str:
    """Drop ``_x_`` and ``*x*`` marks around a word; ``vs2_x`` keeps its underscore."""
    words = text.split(" ")
    for i, word in enumerate(words):
        for mark in ("_", "*"):
            # Twice for ``__x__``. A list marker such as ``***`` has no word inside.
            while True:
                head, tail = word.find(mark), word.rfind(mark)
                if not (
                    0 <= head < tail
                    and any(c.isalnum() for c in word[head + 1 : tail])
                    and (head == 0 or not word[head - 1].isalnum())
                    and (tail == len(word) - 1 or not word[tail + 1].isalnum())
                ):
                    break
                word = word[:head] + word[head + 1 : tail] + word[tail + 1 :]
        words[i] = word
    return " ".join(words)


def _heading(line: str) -> int:
    level = len(line) - len(line.lstrip("="))
    return level if level >= 2 and line[level : level + 1] == " " else 0


def _sections(lines: list[str]) -> list[tuple[str, int, list[str]]]:
    """(title, line number, body lines) of each heading, up to the next heading."""
    found: list[tuple[str, int, list[str]]] = []
    fence = ""
    for number, line in enumerate(lines, 1):
        stripped = line.strip()
        if stripped in ("----", "....", "--", "====", "|===") and fence in ("", stripped):
            fence = "" if fence else stripped
        if not fence and _heading(line):
            found.append((line.lstrip("= ").strip(), number, []))
        elif found:
            found[-1][2].append(line)
    return found


def _blocks(body: list[str]) -> list[tuple[str, list[str]]]:
    """``(kind, lines)`` runs: ``text`` paragraphs, ``table`` rows and ``code`` listings."""
    blocks: list[tuple[str, list[str]]] = []
    text: list[str] = []
    fence = ""
    admonition = False
    kept: list[str] = []

    def flush() -> None:
        if text:
            blocks.append(("text", list(text)))
            text.clear()

    for line in body:
        stripped = line.strip()
        if fence:
            if stripped == fence:
                if fence in ("----", "--"):
                    blocks.append(("code", kept))
                elif fence == "|===":
                    blocks.append(("table", kept))
                fence, kept, admonition = "", [], False
            elif not admonition:
                kept.append(line)
        elif stripped in ("----", "....", "--", "====", "|===", "////"):
            flush()
            fence = stripped
        elif stripped.startswith(("[NOTE", "[TIP", "[IMPORTANT")):
            flush()
            admonition = True
        elif stripped.startswith(("NOTE:", "TIP:", "IMPORTANT:")):
            flush()
            admonition = True
        elif not stripped:
            flush()
            # The paragraph form of an admonition ends at the first empty line.
            admonition = False
        elif admonition:
            pass
        elif stripped.startswith(("//", "include::", "<<<", "image::", "ifdef::", "endif::")):
            flush()
        elif stripped[:1] == "[" and stripped[-1:] == "]":
            # A block attribute or an anchor on its own line.
            flush()
        elif stripped.startswith("[[") and stripped.find("]]") == len(stripped) - 2:
            flush()
        else:
            if stripped.startswith(("* ", "** ", ". ", ".. ")):
                flush()
            text.append(stripped)
    flush()
    return blocks


def _prose(blocks: list[tuple[str, list[str]]], titles: dict[str, str]) -> str:
    paragraphs = []
    # A block title such as ".Vector compare mapping" introduces a table or a listing.
    blocks = [
        (kind, lines)
        for kind, lines in blocks
        if not (kind == "text" and lines[0].startswith(".") and lines[0][1:2] not in (" ", "."))
    ]
    for i, (kind, lines) in enumerate(blocks):
        if kind == "text":
            text = unemphasize(_inline(" ".join(lines), titles))
            if text.startswith((". ", ".. ", "** ")):
                text = "* " + text.split(" ", 1)[1]
            if not text:
                continue
            # A lead-in to a listing or a figure that the page does not show.
            shown = i + 1 >= len(blocks) or blocks[i + 1][0] != "code"
            dropped = text.startswith("Format for ") or (
                not shown and (text.endswith((":", ",")) or "following table" in text)
            )
            if not dropped:
                paragraphs.append(text)
        elif kind == "table":
            rows = [
                unemphasize(_inline(line.strip().lstrip("|").replace(" |", " | "), titles))
                for line in lines
                if line.strip()
            ]
            paragraphs.append("\n".join(rows))
    return "\n\n".join(paragraphs)


def _anchor_titles(files: list[Path]) -> dict[str, str]:
    titles: dict[str, str] = {}
    for path in files:
        pending = ""
        for line in path.read_text().splitlines():
            stripped = line.strip()
            if stripped.startswith("[[") and stripped.endswith("]]"):
                pending = stripped[2:-2].partition(",")[0]
            elif _heading(line):
                if pending:
                    titles[pending] = _inline(line.lstrip("= "), {}).rstrip(".")
                pending = ""
            elif pending and stripped.startswith(".") and stripped[1:2] not in (" ", "."):
                titles[pending] = _inline(stripped[1:], {}).rstrip(".")
                pending = ""
            elif stripped:
                pending = ""
    return titles


def _insn_names(title: str) -> list[str]:
    names = []
    for piece in title.split("insn:")[1:]:
        name, bracket, _ = piece.partition("[")
        if bracket and " " not in name:
            names.append(name.casefold())
    return names


def _labelled(body: list[str]) -> dict[str, list[str]]:
    parts: dict[str, list[str]] = {}
    label = ""
    for line in body:
        stripped = line.strip()
        if stripped.endswith("::") and len(stripped) > 2 and not line[:1].isspace():
            label = stripped if stripped in _LABELS else ""
        elif label:
            parts.setdefault(label, []).append(line)
    return parts


def _mnemonic_template(mnemonic: str) -> str:
    """``vlseg3e8ff.v`` as the manual writes it: ``vlseg<nf>e<eew>ff.v``."""
    head, seg, tail = mnemonic.partition("seg")
    if not seg:
        return mnemonic
    rest = tail.lstrip("0123456789")
    kind = "ei" if rest.startswith("ei") else "e"
    after = rest.removeprefix(kind).lstrip("0123456789")
    return f"{head}seg<nf>{kind}<eew>{after}"


def _listing_lines(blocks: list[tuple[str, list[str]]]) -> dict[str, tuple[bool, str, str]]:
    """``mnemonic -> (generic, own operation lines, group comment)`` of one section."""
    found: dict[str, tuple[bool, str, str]] = {}
    for kind, lines in blocks:
        if kind != "code":
            continue
        header: list[str] = []
        above: list[str] = []
        in_code = False
        for raw in lines:
            line = raw.strip()
            if not line:
                header, above, in_code = [], [], False
                continue
            if line.startswith("#"):
                if in_code:
                    above.append(line)
                else:
                    header.append(line)
                continue
            words = line.split()
            name = words[0].casefold()
            if not (name.startswith("v") and len(words) > 1):
                continue
            generic = words[1].rstrip(",") in _GENERIC_OPERANDS
            own = "\n".join([*header, *above, line])
            comment = header[0].lstrip("# ") if len(header) == 1 else ""
            # "# Format" heads the syntax templates and names no instruction.
            comment = "" if comment == "Format" else comment
            known = found.get(name)
            if known is None or (generic and not known[0]):
                found[name] = (generic, own, comment)
            elif generic == known[0] and line not in known[1]:
                found[name] = (generic, f"{known[1]}\n{line}", known[2])
            above, in_code = [], True
    return found


def _has_formula(lines: str) -> bool:
    """Whether a comment states a result, as ``# vd[i] = ...`` does."""
    notes = (line.partition("#")[2] for line in lines.splitlines())
    return any("=" in note and "[" in note for note in notes)


def _summary(comment: str, title: str) -> str:
    """The comment above a listing group when it is a name, else the section title."""
    text = comment.rstrip(".:")
    if not text or "=" in text or "[" in text or len(text.split()) > 12:
        text = title
    return text


def manual_entries(isa_root: Path, commit: str, mnemonics: list[str]) -> dict[str, dict[str, str]]:
    """``mnemonic -> {summary, description, operation, syntax, title, url}`` from the manual.

    ``syntax`` is the assembly lines of a listing. Lines with no formula are no operation.
    """
    source = isa_root / SOURCE_DIR
    files = sorted(source.glob("*.adoc"))
    titles = _anchor_titles(files)
    wanted = set(mnemonics)
    entries: dict[str, dict[str, str]] = {}
    listed: dict[str, tuple[bool, dict[str, str]]] = {}
    for path in files:
        url = f"{PROJECT_URL}/blob/{commit}/{SOURCE_DIR}/{path.name}?plain=1"
        for title, number, body in _sections(path.read_text().splitlines()):
            # One heading (vsm4k.vi) names its instruction without ``insn:``.
            names = _insn_names(title) or ([title.casefold()] if title.casefold() in wanted else [])
            title = _inline(title, titles)
            where = {"title": title, "url": f"{url}#L{number}"}
            parts = _labelled(body) if names else {}
            if parts:
                synopsis = _prose(_blocks(parts.get("Synopsis::", [])), titles)
                description = _prose(_blocks(parts.get("Description::", [])), titles)
                operation = next(
                    (
                        "\n".join(lines).strip()
                        for kind, lines in _blocks(parts.get("Operation::", []))
                        if kind == "code"
                    ),
                    "",
                )
                # ``insn:vfwmaccbf16[]`` stands for its .vv and .vf forms.
                for name in (m for m in wanted if m in names or m.rpartition(".")[0] in names):
                    entries.setdefault(
                        name,
                        where
                        | {
                            "summary": " ".join(synopsis.split()),
                            "description": description,
                            "operation": operation,
                            "syntax": "",
                        },
                    )
                continue
            prose = wanted.intersection(_PROSE_SECTIONS.get(title, ()))
            if prose:
                text = _prose(_blocks(body), titles)
                for name in prose:
                    entries.setdefault(
                        name,
                        where
                        | {"summary": title, "description": text, "operation": "", "syntax": ""},
                    )
                continue
            if path.name != VECTOR_FILE:
                continue
            blocks = _blocks(body)
            lines = _listing_lines(blocks)
            if not lines:
                continue
            description = _prose(blocks, titles)
            for mnemonic in wanted:
                hit = lines.get(mnemonic)
                template = lines.get(_mnemonic_template(mnemonic))
                # The segment template wins against an example line.
                if template and template[0] and template is not hit:
                    hit = template
                if hit is None:
                    continue
                generic, operation, comment = hit
                known = listed.get(mnemonic)
                if known is None or (generic and not known[0]):
                    listed[mnemonic] = (
                        generic,
                        where
                        | {
                            "summary": _summary(comment, title),
                            "description": description,
                            "operation": operation if _has_formula(operation) else "",
                            "syntax": operation,
                        },
                    )
    if not listed or not entries:
        raise SystemExit(f"no instruction text found in {source}")
    # A section that the manual renamed must not drop its text without a message.
    expected = wanted.intersection(m for group in _PROSE_SECTIONS.values() for m in group)
    if missing := expected - set(entries):
        raise SystemExit(f"no manual section for {sorted(missing)}")
    for mnemonic, (_generic, entry) in listed.items():
        entries[mnemonic] = entry
    return entries
