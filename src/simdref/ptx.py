"""NVIDIA PTX ISA Sphinx HTML parsing and derived instruction rows.

The PTX ISA reference is one Sphinx page. An instruction section holds a
"Title: op" heading, a title line ("name: brief"), a Syntax block with
template lines and qualifier sets, and notes blocks with PTX ISA version
and sm floors. Each rubric sub-section (Description, Semantics, Notes,
Examples, ...) becomes one entry of the row's description dict, in page
order, Syntax kept. The title line leads the row's summary instead.
"""

from __future__ import annotations

import html
import itertools
import json
from dataclasses import replace
from typing import Any

from simdref.asmline import split_operands
from simdref.catkey import build_key as _build_key
from simdref.catkey import normalize_isa as _normalize_isa
from simdref.docblocks import merge_doc_entries
from simdref.htmltext import strip_html, tag_at
from simdref.models import InstructionRecord
from simdref.urls import resolve_url

BUNDLE_FORMAT = "ptx-isa-v1"
PTX_ISA_DOC_URL = "https://docs.nvidia.com/cuda/parallel-thread-execution/"

_RUBRIC_SYNTAX = '<p class="rubric">Syntax</p>'
_RUBRIC_PTX_NOTES = '<p class="rubric">PTX ISA Notes</p>'
_RUBRIC_TARGET_NOTES = '<p class="rubric">Target ISA Notes</p>'
_RUBRIC_OPEN = '<p class="rubric">'


def _plain(fragment: str) -> str:
    """Tag-stripped, unescaped text of one HTML fragment, one space per gap."""
    clean = strip_html(fragment, (("tags", ("span", "code"), ""),), generic="")
    return " ".join(html.unescape(clean).split())


def _token_char(char: str) -> bool:
    return char.isalnum() or char in "._:"


def _looks_like_op(token: str) -> bool:
    """Op-shaped: dotted segments of letters, digits, '_' or ':'."""
    if not token:
        return False
    for segment in token.split("."):
        if not segment or not all(_token_char(char) for char in segment):
            return False
    return True


def _next_section(doc: str, pos: int) -> tuple[int, int, str] | None:
    """Next <section id="..."> at or after pos: (start, end, id).

    end sits past the matching </section>. An unterminated section runs
    to the end of the document.
    """
    cursor = pos
    while True:
        start = doc.find('<section id="', cursor)
        if start < 0:
            return None
        open_end = doc.find('">', start)
        if open_end < 0:
            cursor = start + 1
            continue
        section_id = doc[start + len('<section id="') : open_end]
        depth = 1
        probe = open_end + 2
        while depth > 0:
            nxt_open = doc.find("<section", probe)
            nxt_close = doc.find("</section>", probe)
            if nxt_close < 0:
                return start, len(doc), section_id
            if 0 <= nxt_open < nxt_close:
                depth += 1
                probe = nxt_open + 8
            else:
                depth -= 1
                probe = nxt_close + 10
        return start, probe, section_id


def _heading(text: str) -> str:
    """Plain text of the first <h1>..<h8> in the section, else ""."""
    probe = 0
    while True:
        hit = tag_at(text, probe)
        if hit is None:
            return ""
        start, end, inner = hit
        if len(inner) >= 2 and inner[0] == "h" and inner[1] in "12345678":
            close = text.find(f"</h{inner[1]}>", end)
            if close < 0:
                return ""
            return _plain(text[end:close])
        probe = start + 1


def _op_prefix(token: str) -> str:
    index = 0
    while index < len(token) and (
        token[index].islower() or token[index].isdigit() or token[index] in "._:"
    ):
        index += 1
    return token[:index]


def _heading_parts(heading: str) -> tuple[str, list[str]] | None:
    """(category, op names) from "Title: op, op" text, else None.

    Each op part takes its leading op-shaped prefix, so a trailing
    headerlink glyph drops off.
    """
    index = 0
    while index < len(heading) and (heading[index].isdigit() or heading[index] == "."):
        index += 1
    text = heading[index:].strip()
    # The first colon: "mma.sp::ordered_metadata" has colons of its own.
    head, sep, tail = text.partition(":")
    if not sep or not tail.strip():
        return None
    ops = [_op_prefix(part.strip()) for part in tail.split(",")]
    if not ops or not all(_looks_like_op(op) for op in ops):
        return None
    return head.strip(), ops


def _tag_name(inner: str) -> tuple[str, bool]:
    """(casefolded tag name, is closing) of one tag_at candidate."""
    raw = inner.strip()
    closing = raw.startswith("/")
    words = (raw[1:] if closing else raw).split(None, 1)
    return (words[0].casefold() if words else ""), closing


def _comment_end(body: str, start: int, end: int) -> int:
    """Position after an HTML comment whose tag_at candidate ends at end."""
    stop = body.find("-->", end)
    return stop + 3 if stop >= 0 else end


def _syntax_blocks(body: str) -> list[str]:
    """Texts of the <pre> blocks after the Syntax rubric.

    One Syntax region can hold several pre blocks (one per form group,
    as in the mma section); every block up to the next rubric or section
    boundary counts. The shared tag scanner matches exact tag names,
    case insensitively, so ``<PRE>`` counts and an HTML comment is not a
    boundary.
    """
    mark = body.find(_RUBRIC_SYNTAX)
    # The Syntax of a nested section belongs to that section.
    if mark < 0 or 0 <= body.find("<section", 1) < mark:
        return []
    texts: list[str] = []
    pos = mark + len(_RUBRIC_SYNTAX)
    while True:
        found = tag_at(body, pos)
        if found is None:
            return texts
        start, end, inner = found
        if inner.lstrip().startswith("!"):
            pos = _comment_end(body, start, end)
            continue
        name, closing = _tag_name(inner)
        if name == "section" or (name == "p" and not closing and 'class="rubric"' in inner):
            return texts
        if name == "pre" and not closing:
            close = end
            while True:
                nxt = tag_at(body, close)
                if nxt is None:
                    return texts
                stop, close_end, close_inner = nxt
                if close_inner.lstrip().startswith("!"):
                    close = _comment_end(body, stop, close_end)
                    continue
                close_name, close_closing = _tag_name(close_inner)
                if close_name == "pre" and close_closing:
                    break
                close = close_end
            texts.append(html.unescape(strip_html(body[end:stop], (), generic="")))
            pos = close_end
            continue
        pos = end


def _split_top_commas(text: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    start = 0
    for index, char in enumerate(text):
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
        elif char == "," and depth == 0:
            parts.append(text[start:index])
            start = index + 1
    parts.append(text[start:])
    return [part.strip() for part in parts if part.strip()]


def _statement_complete(text: str) -> bool:
    """A template line ends at a top-level ';' or at a closed operand list.

    The tensor-copy sections end their statements at ']' or '}' and write
    no ';'. A bare label line ("FP8 floating point type") has neither a
    terminator nor an operand list and drops.
    """
    if _top_level_char(text, ";") >= 0:
        return True
    stripped = text.rstrip()
    return (
        bool(stripped)
        and stripped[-1] in "]}"
        and 0 < stripped.count("[") == stripped.count("]")
        and stripped.count("{") == stripped.count("}")
    )


def _parse_syntax(text: str) -> list[tuple[str, dict[str, list[str]]]]:
    """(template line, its qualifier scope) pairs from one Syntax pre block.

    A set definition binds its values to the forms parsed before it: a
    form group writes its template and then its sets, while other blocks
    write every template first. A form keeps the first definition of each
    name, so later groups do not overwrite it. A name never bound to a
    form falls back to the block's first definition.
    """
    entries: list[tuple[str, dict[str, list[str]]]] = []
    first: dict[str, list[str]] = {}
    lines = [line.strip() for line in text.split("\n")]
    index = 0

    def bind(name: str, values: list[str]) -> None:
        if name not in first:
            first[name] = values
        for _template, scope in entries:
            if not scope.get(name):
                scope[name] = values

    while index < len(lines):
        line = lines[index]
        if not line or line.startswith("//"):
            index += 1
            continue
        equals = line.find("=")
        # The value follows the LAST "=", so `.a = .b = { ... }` matches too.
        after_equals = line.split("=")[-1].lstrip() if equals >= 0 else ""
        if equals >= 0 and after_equals.startswith("{"):
            chunk = line[equals + 1 :]
            depth = chunk.count("{") - chunk.count("}")
            follow = index + 1
            while depth > 0 and follow < len(lines):
                chunk += " " + lines[follow]
                depth += lines[follow].count("{") - lines[follow].count("}")
                follow += 1
            open_b = chunk.find("{")
            close_b = chunk.rfind("}")
            inner = chunk[open_b + 1 : close_b] if open_b >= 0 and close_b > open_b else ""
            # `.dtype = .atype = .btype = { ... }` names three sets.
            for part in line.split("=")[:-1]:
                name = part.strip().lstrip(".")
                if name:
                    bind(name, _split_top_commas(inner))
            index = follow
            continue
        # Template lines wrap in the source: join until the statement is
        # complete. The tensor-copy sections write no ';': their statement
        # ends at its closed operand list, and a bare line there is a group
        # label ("FP8 floating point type") that drops. A complete form
        # stops at a comment, a set definition, a blank line, or the first
        # line of the next form; an incomplete fragment drops there.
        pending = line
        while _top_level_char(pending, ";") < 0:
            if index + 1 >= len(lines):
                break
            follow_line = lines[index + 1]
            if follow_line.startswith("//") or "=" in follow_line or not follow_line:
                break
            if _statement_complete(pending) and _leading_token(follow_line) is not None:
                break
            index += 1
            pending += " " + follow_line
        if _statement_complete(pending):
            entries.append((pending, {}))
        index += 1
    for _template, scope in entries:
        for name, values in first.items():
            if not scope.get(name):
                scope[name] = values
    return entries


def _top_level_char(tail: str, char: str) -> int:
    depth = 0
    for index, probe in enumerate(tail):
        if probe in "[{":
            depth += 1
        elif probe in "]}":
            depth -= 1
        elif probe == char and depth == 0:
            return index
    return -1


def _leading_token(template: str) -> str | None:
    """Op-shaped leading token of a template line, else None.

    Optional brace groups directly in the token run ("frob{.fast}.vec")
    are skipped, not part of the token. The dot before a group
    ("sust.b.{1d,2d}") belongs to the group.
    """
    parts: list[str] = []
    index = 0
    while index < len(template):
        char = template[index]
        if char.isalnum() or char in "._:":
            start = index
            while index < len(template) and (template[index].isalnum() or template[index] in "._:"):
                index += 1
            parts.append(template[start:index])
        elif char == "{":
            close = template.find("}", index)
            if close < 0:
                return None
            if parts:
                parts[-1] = parts[-1].removesuffix(".")
            index = close + 1
            if index >= len(template) or template[index] != ".":
                break
        else:
            break
    token = "".join(parts)
    return token.casefold() if _looks_like_op(token) else None


def _template_parts(
    template: str, set_names: frozenset[str], op_names: list[str]
) -> tuple[str, str] | None:
    """(mnemonic, form) from one template line, else None.

    The mnemonic is the leading literal token minus the segments that
    name a qualifier set of the block. When that drop would lose the
    section's instruction name (``tcgen05.wait_operation`` names a set,
    not the op), the key takes the section's op name with the literal
    tail instead. The form is the operand tail up to the first top-level
    semicolon.
    """
    token = _leading_token(template)
    if token is None:
        return None
    # Tail starts at the first non-token char outside a brace group.
    probe = 0
    depth = 0
    while probe < len(template):
        char = template[probe]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
        elif depth == 0 and not (char.isalnum() or char in "._:"):
            break
        probe += 1
    tail = template[probe:]
    semicolon = _top_level_char(tail, ";")
    form = " ".join(tail[:semicolon].split()) if semicolon >= 0 else " ".join(tail.split())
    chain = [seg for seg in token.split(".") if seg not in set_names]
    if not chain:
        chain = token.split(".")
    mnemonic = ".".join(chain)
    ops = [name.casefold().split(".") for name in op_names]
    placeholders = {name.casefold() for name in set_names}
    if not any(_op_covers(op, chain, frozenset()) for op in ops):
        for op in ops:
            if _op_covers(op, token.split("."), placeholders):
                tail = [seg for seg in token.split(".")[len(op) :] if seg not in set_names]
                mnemonic = ".".join([*op, *tail])
                break
    return mnemonic, form


def _op_covers(op: list[str], segs: list[str], placeholders: frozenset[str] | set[str]) -> bool:
    """True when segs start with the op's segments.

    Segment names match exactly, never by character prefix ("waiting" is
    not "wait"). A declared placeholder segment stands in for its op
    segment on the original token when it extends that segment
    (``wait_operation`` covers ``wait``, while ``vop`` does not cover
    ``vadd``).
    """
    if len(segs) < len(op):
        return False
    return all(
        seg == name or (seg in placeholders and seg.startswith(name)) for name, seg in zip(op, segs)
    )


def _notes_prose(body: str, marker: str) -> str:
    """Plain text from a notes rubric to the next rubric or section end."""
    mark = body.find(marker)
    if mark < 0:
        return ""
    start = mark + len(marker)
    stop = len(body)
    for stop_marker in (_RUBRIC_OPEN, "</section>"):
        candidate = body.find(stop_marker, start)
        if candidate >= 0 and candidate < stop:
            stop = candidate
    return _plain(body[start:stop])


_PROSE_BLOCKS = (
    ("close", ("p",), "\n"),
    ("close", ("li",), "\n"),
    ("close", ("tr",), "\n"),
    ("close", ("dd",), "\n"),
    # A term and its definition stay on one line.
    ("close", ("dt",), ": "),
    ("br", (), "\n"),
)


def _prose(fragment: str) -> str:
    """Plain text of one prose fragment: one line per block element.

    Source line wraps inside a paragraph carry no meaning, so newlines
    flatten before the tag strip. A tag never separates words: the
    strip keeps the text runs as the page renders them.
    """
    flat = fragment.replace("\n", " ")
    # U+F0C1 is the link icon of a table caption.
    text = html.unescape(strip_html(flat, _PROSE_BLOCKS, generic="")).replace("\uf0c1", "")
    lines = (" ".join(line.split()) for line in text.split("\n"))
    return "\n".join(line for line in lines if line)


def _code(fragment: str) -> str:
    """Verbatim text of one code block: line breaks kept."""
    text = html.unescape(strip_html(fragment, (), generic=""))
    return "\n".join(line.rstrip() for line in text.split("\n")).strip("\n")


def _region_text(body: str) -> str:
    """Text of one sub-section region: prose lines and verbatim code blocks."""
    parts: list[str] = []
    pos = 0
    while True:
        open_pre = body.find("<pre", pos)
        if open_pre < 0:
            parts.append(_prose(body[pos:]))
            break
        parts.append(_prose(body[pos:open_pre]))
        tag_end = body.find(">", open_pre)
        close_pre = body.find("</pre>", tag_end) if tag_end >= 0 else -1
        if close_pre < 0:
            break
        parts.append(_code(body[tag_end + 1 : close_pre]))
        pos = close_pre + len("</pre>")
    return "\n".join(part for part in parts if part)


def _region_blocks(body: str) -> list[dict[str, Any]]:
    """C.1 blocks of one sub-section region, in page order.

    Prose becomes paragraphs, lists and definition lists; each ``pre``
    becomes a code block with the language the page class names ('ptx'
    inside the PTX ISA source).
    """
    from simdref.docblocks import blocks_of, build_tree

    return blocks_of(build_tree(body), "ptx")


def _code_texts(fragment: str) -> list[str]:
    """Plain text inside each <code> element of the fragment, in order."""
    out: list[str] = []
    probe = 0
    while True:
        start = fragment.find("<code", probe)
        if start < 0:
            return out
        open_end = fragment.find(">", start)
        close = fragment.find("</code>", open_end) if open_end >= 0 else -1
        if close < 0:
            return out
        text = _plain(fragment[open_end + 1 : close])
        if text:
            out.append(text)
        probe = close + len("</code>")


def _title_names(inner: str) -> list[str] | None:
    """Names of a title-line rubric, else None.

    The instruction section's title line is "name: brief": its rubric
    heading holds the names as code elements and nothing precedes the
    first one. A rubric such as "Examples of <code>.f64</code> ..." also
    carries code, but its first element is not a code element.
    """
    hit = tag_at(inner, 0)
    if hit is None:
        return None
    start, _end, tag = hit
    name = tag.casefold().split(" ")[0].rstrip("/")
    if inner[:start].strip() or name != "code":
        return None
    names = _code_texts(inner)
    return names or None


def _sub_sections(
    body: str, lead_names: list[str]
) -> list[tuple[list[str], str, str, bool, list[dict[str, Any]]]]:
    """(names, heading, text, is_lead, blocks) of each sub-section.

    A rubric <p> opens a sub-section and its region runs to the next
    rubric. The lead region before the first rubric and each title-line
    rubric carry the names of their title line: the code texts of the
    rubric, or the section's op names for the lead. A nested section
    never belongs to the parent's sub-sections.
    """
    outer_end = body.find('">')
    nested = body.find("<section", outer_end + 2 if outer_end >= 0 else 0)
    own = body[:nested] if nested >= 0 else body
    stop = own.find("</section>")
    if stop >= 0:
        own = own[:stop]
    content_start = 0
    probe = 0
    while True:
        hit = tag_at(own, probe)
        if hit is None:
            break
        start, end, inner = hit
        if len(inner) >= 2 and inner[0] == "h" and inner[1] in "12345678":
            close = own.find(f"</h{inner[1]}>", end)
            if close >= 0:
                content_start = own.find(">", close) + 1
            break
        probe = start + 1
    spans: list[tuple[list[str], str, int]] = []
    opens: list[int] = []
    probe = content_start
    while True:
        start = own.find(_RUBRIC_OPEN, probe)
        if start < 0:
            break
        close = own.find("</p>", start)
        if close < 0:
            break
        opens.append(start)
        inner = own[start + len(_RUBRIC_OPEN) : close]
        spans.append((_title_names(inner) or [], _plain(inner), close + 4))
        probe = close + 4
    out: list[tuple[list[str], str, str, bool, list[dict[str, Any]]]] = []
    lead_region = own[content_start : opens[0] if opens else len(own)]
    lead = _region_text(lead_region)
    if lead:
        out.append((list(lead_names), "", lead, True, _region_blocks(lead_region)))
    for index, (names, heading, region_start) in enumerate(spans):
        region_end = opens[index + 1] if index + 1 < len(opens) else len(own)
        region = own[region_start:region_end]
        out.append((names, heading, _region_text(region), False, _region_blocks(region)))
    return out


def _brief_for(
    subs: list[tuple[list[str], str, str, bool, list[dict[str, Any]]]], mnemonic: str
) -> tuple[str, bool]:
    """(text, is_lead) of the title line that claims the row's mnemonic.

    A name whose whole dot-segment list prefixes the mnemonic, or the
    reverse, claims the row; the longest claim wins and a rubric title
    line beats the lead at equal length. A section with one title line
    gives its text to every row.
    """
    titles = [entry for entry in subs if entry[0]]
    if not titles:
        return "", False
    if len(titles) == 1:
        return titles[0][2], titles[0][3]
    segments = [seg for seg in mnemonic.split(".") if seg]
    best_score = (-1, 0)
    best: tuple[str, bool] = ("", False)
    for names, heading, text, is_lead, _blocks in titles:
        for name in names:
            named = [seg for seg in name.split(".") if seg]
            shared = 0
            while (
                shared < len(named) and shared < len(segments) and named[shared] == segments[shared]
            ):
                shared += 1
            if shared == 0 or (shared != len(named) and shared != len(segments)):
                continue
            score = (shared, 0 if heading else -1)
            if score > best_score:
                best_score = score
                best = (text, is_lead)
    return best


def _first_sentence(text: str) -> str:
    """First sentence of the text: the lead up to its closing period.

    A period inside an abbreviation ("e.g.") is not a sentence end. A
    newline after the period ends the sentence even at lowercase.
    """
    index = 0
    while True:
        dot = text.find(".", index)
        if dot < 0:
            return text.strip()
        if dot >= 2 and text[dot - 2] == "." and text[dot - 1].isalpha():
            index = dot + 1
            continue
        cursor = dot + 1
        while cursor < len(text) and text[cursor] in " \t\n":
            cursor += 1
        gap = text[dot + 1 : cursor]
        if cursor >= len(text) or "\n" in gap or text[cursor].isupper():
            return text[: dot + 1].strip()
        index = dot + 1


def _ptx_versions(prose: str) -> list[str]:
    """Version numbers stated after "PTX ISA" or "PTX ISA version", in order."""
    versions: list[str] = []
    marker = "PTX ISA"
    prose = prose.replace("PTX ISA version ", "PTX ISA ")
    index = 0
    while True:
        index = prose.find(marker, index)
        if index < 0:
            return versions
        cursor = index + len(marker)
        while cursor < len(prose) and prose[cursor].isspace():
            cursor += 1
        end = cursor
        while end < len(prose) and (prose[end].isdigit() or prose[end] == "."):
            end += 1
        number = prose[cursor:end].rstrip(".")
        if "." in number and number not in versions:
            versions.append(number)
        index = end if end > cursor else cursor + 1


def _sm_floors(prose: str) -> list[str]:
    """sm_XX tokens stated in the prose, in order."""
    floors: list[str] = []
    index = 0
    while True:
        index = prose.find("sm_", index)
        if index < 0:
            return floors
        if index > 0 and (prose[index - 1].isalnum() or prose[index - 1] == "_"):
            index += 3
            continue
        if index + 3 >= len(prose) or not prose[index + 3].isdigit():
            index += 3
            continue
        end = index + 3
        while end < len(prose) and (prose[end].isalnum() or prose[end] == "_"):
            end += 1
        token = prose[index:end]
        if token not in floors:
            floors.append(token)
        index = end


def _section_rows(body: str, section_id: str) -> list[dict[str, Any]]:
    parts = _heading_parts(_heading(body))
    if parts is None:
        return []
    category, ops = parts
    syntax_texts = _syntax_blocks(body)
    if not syntax_texts:
        return []
    entries = []
    for template, sets in (entry for text in syntax_texts for entry in _parse_syntax(text)):
        # "vop.dtype a, b;" with "vop = { vadd, vsub }" writes two instructions.
        head = template.partition(".")[0]
        names = [name for name in sets.get(head, []) if name in ops]
        for name in names:
            own = {key: values for key, values in sets.items() if key != head}
            entries.append((template.replace(head, name, 1), own))
        if not names:
            entries.append((template, sets))
    if not entries:
        return []
    versions = _ptx_versions(_notes_prose(body, _RUBRIC_PTX_NOTES))
    floors = _sm_floors(_notes_prose(body, _RUBRIC_TARGET_NOTES))
    subs = _sub_sections(body, ops)
    url = resolve_url(PTX_ISA_DOC_URL, "#" + section_id)
    from simdref.docblocks import build_tree, page_heading

    title = page_heading(build_tree(body))
    rows: list[dict[str, Any]] = []
    for template, qualifiers in entries:
        parsed = _template_parts(template, frozenset(qualifiers), ops)
        if parsed is None:
            continue
        mnemonic, form = parsed
        # Every row of the section shares the sub-section blocks; the
        # description dict alone names the row's own Syntax line. The
        # blocks keep every line of the page's pre element: a code
        # block truncated to the template line drops the qualifier
        # set lines. The title line (name: brief) leads the summary
        # and is not a sub-section.
        description: dict[str, str] = {}
        doc_sections: list[dict[str, Any]] = []
        for names, heading, text, _is_lead, blocks in subs:
            if names:
                continue
            value = template if heading == "Syntax" else text
            if not value:
                continue
            prior = description.get(heading)
            description[heading] = f"{prior}\n{value}" if prior else value
            if blocks:
                doc_sections.append({"heading": heading, "shared": False, "blocks": blocks})
        brief, brief_lead = _brief_for(subs, mnemonic)
        rows.append(
            {
                "mnemonic": mnemonic,
                "form": form,
                "category": category,
                "syntax": template,
                "brief": brief,
                "brief_lead": brief_lead,
                "description": description,
                "qualifiers": dict(qualifiers),
                "ptx_isa": list(versions),
                "sm": list(floors),
                "url": url,
                "doc_sources": [
                    {
                        "source": "ptx-isa",
                        # No "page" key: each manual section stays its own titled entry.
                        "url": url,
                        "title": title,
                        "heading": "",
                        "shared": False,
                        "sections": doc_sections,
                    }
                ],
            }
        )
    return rows


def _merge_key_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One row per catalog key: catkey.build_key(mnemonic, form) is the
    row identity, as for every ISA. Template lines that share a key
    (`add.type1` and `add{.sat}.type2`) merge: Syntax lists every line,
    qualifier sets and version facts are unioned in document order. A row
    of several manual sections keeps the text of each under its title. The
    `urls` list names the section of each Syntax line, so a concrete
    spelling can still reach the section that documents it.
    """
    merged: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    texts: dict[str, dict[str, tuple[str, dict[str, str]]]] = {}
    for row in rows:
        key = _build_key(str(row.get("mnemonic", "")), str(row.get("form", "")))
        if not key:
            continue
        section = (row.get("doc_sources") or [{}])[0]
        _title, parts = texts.setdefault(key, {}).setdefault(
            str(row.get("url") or ""), (str(section.get("title") or ""), {})
        )
        for heading, text in (row.get("description") or {}).items():
            prior = parts.get(heading, "")
            if text not in prior:
                parts[heading] = f"{prior}\n{text}" if prior else text
        entry = merged.get(key)
        if entry is None:
            entry = dict(row)
            entry["syntax"] = [row["syntax"]] if row.get("syntax") else []
            entry["urls"] = [str(row.get("url") or "")] if row.get("syntax") else []
            entry["doc_sources"] = list(row.get("doc_sources") or [])
            categories = str(row.get("category", ""))
            entry["category"] = [categories] if categories else []
            merged[key] = entry
            order.append(key)
            continue
        syntax = row.get("syntax")
        if syntax and syntax not in entry["syntax"]:
            entry["syntax"].append(syntax)
            entry["urls"].append(str(row.get("url") or ""))
        category = str(row.get("category", ""))
        if category and category not in entry["category"]:
            entry["category"].append(category)
        brief = str(row.get("brief") or "")
        prior_brief = str(entry.get("brief") or "")
        if brief and brief not in prior_brief:
            if prior_brief and not row.get("brief_lead") and entry.get("brief_lead"):
                # A rubric title line's brief leads the merged summary.
                entry["brief"] = f"{brief}\n{prior_brief}"
                entry["brief_lead"] = False
            else:
                entry["brief"] = f"{prior_brief}\n{brief}" if prior_brief else brief
        for name, tokens in (row.get("qualifiers") or {}).items():
            known = entry["qualifiers"].setdefault(name, [])
            for token in tokens:
                if token not in known:
                    known.append(token)
        for field in ("ptx_isa", "sm"):
            for value in row.get(field) or []:
                if value not in entry[field]:
                    entry[field].append(value)
        for doc_entry in row.get("doc_sources") or []:
            merge_doc_entries(entry["doc_sources"], doc_entry)
    out: list[dict[str, Any]] = []
    for key in order:
        entry = merged[key]
        entry["syntax"] = "\n".join(entry["syntax"])
        entry["category"] = ", ".join(entry["category"])
        sections = list(texts[key].values())
        entry["description"] = {
            heading: "\n".join(
                f"[{title}]\n{parts[heading]}" if len(sections) > 1 else parts[heading]
                for title, parts in sections
                if heading in parts
            )
            for heading in dict.fromkeys(name for _title, parts in sections for name in parts)
        }
        if entry["syntax"]:
            entry["description"]["Syntax"] = entry["syntax"]
        out.append(entry)
    return out


def derive_rows(html: str) -> list[dict[str, Any]]:
    """Derived field dicts for every PTX instruction section in the page.

    One row per catalog key. A section without a Syntax block yields no
    rows. A section that fails to parse is skipped; the walk continues.
    """
    # 2^126, not 2126, once the tags are gone. "5th" keeps its form.
    html = html.replace("<sup>", "<sup>^").replace("<sup>^th<", "<sup>th<")
    rows: list[dict[str, Any]] = []
    pos = 0
    while True:
        section = _next_section(html, pos)
        if section is None:
            return _merge_key_rows(rows)
        start, end, section_id = section
        pos = start + 1
        try:
            rows.extend(_section_rows(html[start:end], section_id))
        except Exception:
            continue


def _claim(line: str, mnemonic: str) -> int:
    """How closely a notes line names the row: 0 other forms, 1 the whole section."""
    if line.startswith(("Introduced ", "Requires ", "Supported ")):
        return 1
    subject = line
    for verb in (" introduced ", " requires ", " require ", " supported "):
        subject = subject.partition(verb)[0]
    names = subject.replace(" and ", ", ").split(", ")
    return max(1 + len(name) if f"{mnemonic}.".startswith(f"{name}.") else 0 for name in names)


def _several_sections(description: dict[str, str]) -> bool:
    """True when the flat text starts with a section title."""
    return str(description.get("Description") or "").startswith("[")


def stated_facts(mnemonic: str, description: dict[str, str], *, own: bool = False) -> list[str]:
    """One sentence of each notes section, verbatim: the closest to the row.

    The notes are free prose about many forms, so a number without its
    sentence can be wrong for the row. With ``own``, a sentence about other
    forms gives no fact. A row of several manual sections gives none: no
    sentence of one section is true for the others.
    """
    if _several_sections(description):
        return []
    facts: list[str] = []
    for heading in ("PTX ISA Notes", "Target ISA Notes"):
        lines = str(description.get(heading) or "").splitlines()
        if not lines:
            continue
        claims = [_claim(line, mnemonic) for line in lines]
        if own and not any(claims):
            continue
        best = claims.index(max(claims))
        fact = _first_sentence(lines[best])
        if fact.endswith(":"):
            targets = itertools.takewhile(lambda line: line.startswith("sm_"), lines[best + 1 :])
            fact = f"{fact} {', '.join(targets)}"
        facts.append(fact.rstrip(".") + ".")
    return facts


def stated_floors(record: InstructionRecord) -> tuple[str, str]:
    """(sm, PTX ISA version) that the notes state for this row, else empty."""
    stated = " ".join(stated_facts(record.mnemonic, record.description, own=True))
    return (_sm_floors(stated) or [""])[0], (_ptx_versions(stated) or [""])[0]


def _generate_summary(row: dict[str, Any]) -> str:
    """The title brief's first sentence plus the version facts.

    The section's title line (name: brief) leads the summary. A row
    without a title brief keeps the first sentence of its Description
    section. A row with neither keeps the generated line of its own
    facts. No doc prose otherwise.
    """
    description = row.get("description") or {}
    facts = stated_facts(str(row.get("mnemonic", "")), description)
    stated = " ".join(facts)
    if _several_sections(description):
        if row.get("ptx_isa") or row.get("sm"):
            facts = ["The notes give the PTX ISA version and target of each form."]
    elif set(row.get("ptx_isa") or []) - set(_ptx_versions(stated)) or set(
        row.get("sm") or []
    ) - set(_sm_floors(stated)):
        facts.append("Some forms differ: see the notes.")
    lead = _first_sentence(str(row.get("brief") or ""))
    if not lead:
        text = str(description.get("Description") or "")
        if _several_sections(description):
            text = text.partition("\n")[2]
        lead = _first_sentence(text)
    if not lead:
        mnemonic = str(row.get("mnemonic", ""))
        category = str(row.get("category", ""))
        parts = (
            [f"{mnemonic} instruction in {category}."] if category else [f"{mnemonic} instruction."]
        )
        names = [name for name, tokens in row.get("qualifiers", {}).items() if tokens]
        if names:
            parts.append("Qualifier sets: " + ", ".join(names) + ".")
        parts.extend(facts)
        return " ".join(parts)
    if facts and lead[-1] not in ".:;!?":
        lead += "."
    return " ".join([lead, *facts])


def _row_list(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        items = payload
    elif isinstance(payload, dict):
        items = payload.get("instructions") or []
    else:
        return []
    return [item for item in items if isinstance(item, dict)]


def parse_ptx_instructions_payload(text: str) -> list[InstructionRecord]:
    """Records from a ptx-isa-v1 bundle dict or raw Sphinx HTML.

    The bundle holds derived row dicts under the "instructions" key.
    Raw HTML is parsed through derive_rows first.
    """
    stripped = text.lstrip()
    if stripped.startswith("{") or stripped.startswith("["):
        rows = _row_list(json.loads(text))
    else:
        rows = derive_rows(text)
    records: list[InstructionRecord] = []
    for row in rows:
        mnemonic = str(row.get("mnemonic") or "").strip()
        if not mnemonic:
            continue
        raw_qualifiers = row.get("qualifiers")
        qualifiers: dict[str, list[str]] = {}
        if isinstance(raw_qualifiers, dict):
            for name, tokens in raw_qualifiers.items():
                if isinstance(tokens, list):
                    cleaned = [str(item).strip() for item in tokens if str(item).strip()]
                    if cleaned:
                        qualifiers[str(name)] = cleaned
        versions = [str(item).strip() for item in (row.get("ptx_isa") or []) if str(item).strip()]
        floors = [str(item).strip() for item in (row.get("sm") or []) if str(item).strip()]
        syntax = str(row.get("syntax") or "").strip()
        metadata: dict[str, str] = {
            "url": resolve_url(PTX_ISA_DOC_URL, str(row.get("url") or "")),
            "ptx_isa": ", ".join(versions),
            "sm": ", ".join(floors),
        }
        line_urls = row.get("urls")
        if isinstance(line_urls, list) and line_urls:
            metadata["urls"] = json.dumps(
                [resolve_url(PTX_ISA_DOC_URL, str(item)) for item in line_urls]
            )
        if qualifiers:
            metadata["qualifiers"] = json.dumps(qualifiers, sort_keys=True)
        raw_description = row.get("description")
        description: dict[str, str] = {}
        if isinstance(raw_description, dict):
            for name, text in raw_description.items():
                cleaned = str(text).strip()
                if cleaned:
                    description[str(name)] = cleaned
        if syntax and "Syntax" not in description:
            # An old bundle carries no sub-sections: Syntax alone.
            description = {"Syntax": syntax, **description}
        full = dict(row)
        full["qualifiers"] = qualifiers
        full["ptx_isa"] = versions
        full["sm"] = floors
        full["description"] = description
        records.append(
            InstructionRecord(
                mnemonic=mnemonic,
                form=str(row.get("form") or "").strip(),
                summary=_generate_summary(full),
                architecture="ptx",
                isa=_normalize_isa(["PTX"]),
                metadata=metadata,
                description=description,
                doc_sources=list(row.get("doc_sources") or []),
                source="ptx-isa",
            )
        )
    return records


def op_chain(token: str) -> tuple[str, tuple[str, ...]]:
    """(base op, modifier segments) of a dotted opcode, lowercase."""
    segments = [seg for seg in token.strip().casefold().split(".") if seg]
    if not segments:
        return "", ()
    return segments[0], tuple(segments[1:])


def _qualifier_tokens(record: InstructionRecord) -> set[str]:
    raw = record.metadata.get("qualifiers", "")
    if not raw:
        return set()
    try:
        qualifiers = json.loads(raw)
    except ValueError:
        return set()
    if not isinstance(qualifiers, dict):
        return set()
    tokens: set[str] = set()
    for value in qualifiers.values():
        if not isinstance(value, list):
            continue
        for item in value:
            token = str(item).strip().lstrip(".")
            if token:
                tokens.add(token)
    return tokens


def _coverage(record: InstructionRecord, modifiers: tuple[str, ...]) -> int:
    """Line modifiers the row's qualifier sets allow."""
    tokens = _qualifier_tokens(record)
    if not tokens or not modifiers:
        return 0
    count = 0
    for modifier in modifiers:
        if any(
            modifier == token
            or token.startswith(modifier + "{")
            or token.startswith(modifier + "::")
            for token in tokens
        ):
            count += 1
    return count


def _operand_count(text: str) -> int:
    return sum(1 for part in split_operands(text) if part)


def pick_form(rows: list[InstructionRecord], token: str, operands: str) -> InstructionRecord | None:
    """The row best matching a line opcode and its operand string.

    Candidates share the line's base op. Rows whose mnemonic is a chain
    prefix of the token beat the rest. Within a pool, higher
    qualifier-vocabulary coverage wins, then the closer operand count.
    """
    base, modifiers = op_chain(token)
    if not base:
        return None
    lowered = token.casefold()
    candidates = [
        row
        for row in rows
        # A NOCASE mnemonic query can return other architectures' rows
        # (bare "nop"): a PTX line keeps ptx rows only.
        if row.architecture == "ptx" and op_chain(row.mnemonic)[0] == base
    ]
    if not candidates:
        return None
    prefixes = [
        row
        for row in candidates
        if row.mnemonic.casefold() == lowered or lowered.startswith(row.mnemonic.casefold() + ".")
    ]
    pool = prefixes if prefixes else candidates
    line_count = _operand_count(operands)
    return min(
        pool,
        key=lambda row: (
            -_coverage(row, modifiers),
            abs(_operand_count(row.form) - line_count),
            row.form,
        ),
    )


def _qualifier_map(record: InstructionRecord) -> dict[str, set[str]]:
    """Casefolded set name -> accepted tokens, from the record's metadata."""
    raw = record.metadata.get("qualifiers", "")
    if not raw:
        return {}
    try:
        qualifiers = json.loads(raw)
    except ValueError:
        return {}
    if not isinstance(qualifiers, dict):
        return {}
    out: dict[str, set[str]] = {}
    for name, tokens in qualifiers.items():
        if not isinstance(tokens, list):
            continue
        values = {str(item).strip().lstrip(".").casefold() for item in tokens if str(item).strip()}
        # ".shared{::cta, ::cluster}" also names shared and each scoped form.
        for value in list(values):
            base, brace, rest = value.partition("{")
            if brace:
                values.add(base)
                values.update(base + item.strip() for item in rest.rstrip("}").split(","))
        if values:
            out[str(name).casefold()] = values
    return out


def _line_vocab(
    template: str, qualifiers: dict[str, set[str]]
) -> tuple[list[str], set[str], set[str]] | None:
    """(required literals, literal names, accepted tokens) of one template's
    opcode run.

    Run segments name a literal or a qualifier set. Brace groups in the run
    add an optional literal or set tokens. The run ends where the operands
    start.
    """
    required: list[str] = []
    literals: set[str] = set()
    accepted: set[str] = set()
    index = 0
    while index < len(template):
        char = template[index]
        if char.isalnum() or char in "._:":
            start = index
            while index < len(template) and (template[index].isalnum() or template[index] in "._:"):
                index += 1
            for segment in template[start:index].split("."):
                name = segment.casefold()
                if not name:
                    continue
                if name in qualifiers:
                    accepted |= qualifiers[name]
                else:
                    required.append(name)
                    accepted.add(name)
        elif char == "{":
            close = template.find("}", index)
            if close < 0:
                return None
            for item in _split_top_commas(template[index + 1 : close]):
                name = item.strip().lstrip(".").casefold()
                if name in qualifiers:
                    accepted |= qualifiers[name]
                elif name:
                    literals.add(name)
                    accepted.add(name)
            index = close + 1
        else:
            break
    if not required and not accepted:
        return None
    literals.update(required)
    return required, literals, accepted


def _part_accepted(part: str, accepted: set[str]) -> bool:
    return part in accepted or any(
        token.startswith(part + "{") or token.startswith(part + "::") for token in accepted
    )


def _line_urls(record: InstructionRecord, syntax: str) -> list[str]:
    """One url per Syntax line; a bundle without per-line urls repeats the
    row's own url."""
    count = len(syntax.split("\n")) if syntax else 0
    urls: list[str] = []
    raw = record.metadata.get("urls", "")
    if raw:
        try:
            parsed = json.loads(raw)
        except ValueError:
            parsed = None
        if isinstance(parsed, list):
            urls = [str(item) for item in parsed]
    if len(urls) != count:
        urls = [record.metadata.get("url", "")] * count
    return urls


# PTX special registers, without component, index and width suffixes.
_SPECIAL_REGISTERS = frozenset(
    "tid ntid laneid warpid nwarpid ctaid nctaid smid nsmid gridid clusterid nclusterid "
    "cluster_ctaid cluster_nctaid cluster_ctarank cluster_nctarank is_explicit_cluster "
    "lanemask_eq lanemask_le lanemask_lt lanemask_ge lanemask_gt clock clock_hi pm envreg "
    "globaltimer globaltimer_lo globaltimer_hi reserved_smem_offset reserved_smem_offset_begin "
    "reserved_smem_offset_end reserved_smem_offset_cap total_smem_size aggr_smem_size "
    "dynamic_smem_size current_graph_exec".split()
)


def _mov_source_operand(operands: str) -> str:
    """The template operand that the source of a mov line takes: "sreg",
    "a" (register or constant), or "" for a symbol or an address."""
    parts = split_operands(operands.split("//")[0])
    source = parts[-1].strip(" ;") if parts else ""
    if source.startswith("%"):
        name = source[1:].split(".")[0].removesuffix("_64").rstrip("0123456789").rstrip("_")
        return "sreg" if name in _SPECIAL_REGISTERS else "a"
    return "a" if not source or source == "WARP_SZ" or source[0] in "-0123456789" else ""


def pick_spelling(
    rows: list[InstructionRecord], spelling: str, operands: str = ""
) -> InstructionRecord | None:
    """The record a concrete PTX spelling names, else None.

    The spelling splits on '.'. Each part must fall in the matched template
    line's vocabulary: a literal op segment, an optional brace literal, or a
    token of one of the line's qualifier sets; the line's required literals
    must appear among the parts. The most specific line wins: the most parts
    matched as literals, then the most required literals, then the closest
    operand count. A mov line takes the template of its source operand first.
    The returned record carries the matched line's section url. The LSP and
    the `isa` CLI both resolve through this one function.
    """
    parts = [part for part in spelling.strip().casefold().split(".") if part]
    if not parts:
        return None
    line_count = _operand_count(operands)
    # The templates of mov differ only in the kind of the source operand.
    source = _mov_source_operand(operands) if parts[0] == "mov" else ""
    best: tuple | None = None
    chosen: tuple[InstructionRecord, str] | None = None
    for row in rows:
        if row.architecture != "ptx":
            continue
        qualifiers = _qualifier_map(row)
        syntax = (row.description or {}).get("Syntax") or ""
        for line, url in zip(syntax.split("\n"), _line_urls(row, syntax)):
            vocab = _line_vocab(line, qualifiers)
            if vocab is None:
                continue
            required, literals, accepted = vocab
            if any(literal not in parts for literal in required):
                continue
            if not all(_part_accepted(part, accepted) for part in parts):
                continue
            rank = (
                bool(source) and row.form.split()[-1:] != [source],
                -sum(1 for part in parts if part in literals),
                -len(required),
                abs(_operand_count(row.form) - line_count),
                row.key,
            )
            if best is None or rank < best:
                best = rank
                chosen = (row, url)
    if chosen is None:
        return None
    row, url = chosen
    if url and url != row.metadata.get("url"):
        return replace(row, metadata={**row.metadata, "url": url})
    return row
