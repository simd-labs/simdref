"""Roff manpage generation for intrinsics and instructions.

``simdref man <name>`` renders a single page on demand; ``simdref
install-manpages`` pre-generates man7 pages into a manpath-visible dir so
plain ``man <name>`` works.
"""

from __future__ import annotations

import json
import hashlib
from collections.abc import Callable
from pathlib import Path

from simdref.cuda_docs import tex_to_text
from simdref.display import display_architecture, doc_math_fields
from simdref.models import Catalog, InstructionRecord, IntrinsicRecord
from simdref.queries import (
    build_intrinsic_instruction_index,
    instruction_rows_for_intrinsic_indexed,
    linked_instruction_records,
)
from simdref.storage import merge_intrinsic_rows


def _roff_escape(text: str) -> str:
    text = text.replace("\\", "\\\\").replace("-", "\\-")
    # roff reads a line that starts with . or ' as a request; \& prevents it.
    # roff joins the lines of a paragraph; .br keeps each line break.
    return "\n.br\n".join(
        rf"\&{line}" if line.startswith((".", "'")) else line for line in text.split("\n")
    )


def _section(title: str, body: str) -> str:
    # Names, code and links get no hyphen and no stretched spaces. .SH resets both.
    return f".SH {title}\n.nh\n.ad l\n{body}\n"


def _text_sections(sections: dict[str, str]) -> list[str]:
    return [_section(title.upper(), _roff_escape(text)) for title, text in sections.items()]


def _metric_lines(record: InstructionRecord) -> list[str]:
    lines = []
    for arch, values in sorted(record.metrics.items()):
        rendered = ", ".join(f"{key}={value}" for key, value in sorted(values.items()))
        lines.append(f"{arch}: {rendered}")
    return lines


def _instruction_perf_lines(linked: list[InstructionRecord]) -> list[str]:
    """Format linked instruction performance data as text lines for man pages."""
    lines = []
    for row in instruction_rows_for_intrinsic_indexed(linked):
        instruction = row.get("instruction", "-")
        uarch = row.get("uarch", "-")
        metrics = {k: v for k, v in row.items() if k not in {"instruction", "uarch"}}
        if metrics and uarch != "-":
            rendered = ", ".join(f"{key}={value}" for key, value in sorted(metrics.items()))
            lines.append(f"{instruction} | {uarch}: {rendered}")
        else:
            lines.append(f"{instruction} | no performance metrics available")
    return lines


def intrinsic_page(
    record: IntrinsicRecord,
    catalog: Catalog | None = None,
    linked_instructions: list[InstructionRecord] | None = None,
) -> str:
    if linked_instructions is None:
        linked_instructions = linked_instruction_records(catalog, record)
    sections = {
        "Description": record.description or "No description available.",
        **record.doc_sections,
    }
    for title in doc_math_fields(record):
        sections[title] = tex_to_text(sections[title])
    synopsis = sections.pop("Prototype", record.signature)
    parts = [f'.TH "{record.name}" "7" "simdref" "simdref" "SIMD Intrinsic Reference"\n']
    brief = (record.description or "intrinsic").split("\n")[0]
    parts.append(_section("NAME", f"{_roff_escape(record.name)} \\- {_roff_escape(brief)}"))
    parts.append(_section("SYNOPSIS", _roff_escape(synopsis)))
    parts.extend(_text_sections(sections))
    parts.append(_section("HEADER", _roff_escape(record.header or "Unknown")))
    if record.url:
        parts.append(_section("SOURCE", _roff_escape(record.url)))
    parts.append(
        _section(
            "ARCHITECTURE", _roff_escape(display_architecture(record.architecture or "Unknown"))
        )
    )
    parts.append(_section("ISA", _roff_escape(", ".join(record.isa) or "Unknown")))
    parts.append(_section("CATEGORY", _roff_escape(record.category or "Unknown")))
    parts.append(
        _section("INSTRUCTIONS", _roff_escape(", ".join(record.instructions) or "None linked"))
    )
    perf_text = _roff_escape(
        "\n".join(_instruction_perf_lines(linked_instructions))
        or "No performance metrics available."
    )
    parts.append(_section("PERFORMANCE DETAILS", perf_text))
    parts.append(_section("NOTES", _roff_escape("; ".join(record.notes) or "None")))
    parts.append(
        _section("SEE ALSO", _roff_escape(", ".join(record.instructions) or "simdref-search(7)"))
    )
    return "".join(parts)


def instruction_page(record: InstructionRecord) -> str:
    parts = [f'.TH "{record.mnemonic}" "7" "simdref" "simdref" "SIMD Instruction Reference"\n']
    # The man index takes one word here: the file name of the page, not the form.
    name = _roff_escape(_safe_page_name(record.mnemonic))
    if record.summary:
        name += f" \\- {_roff_escape(record.summary)}"
    parts.append(_section("NAME", name))
    parts.append(_section("SYNOPSIS", _roff_escape(record.title)))
    sections = {"Description": record.summary, **record.description}
    qualifiers = record.metadata.get("qualifiers")
    if qualifiers and "Syntax" in sections:
        # The flat PTX Syntax holds the template lines only.
        sets = [f".{k} = {{ {', '.join(v)} }};" for k, v in json.loads(qualifiers).items()]
        sections["Syntax"] = "\n".join([sections["Syntax"], *sets])
    parts.extend(_text_sections(sections))
    parts.append(
        _section(
            "ARCHITECTURE", _roff_escape(display_architecture(record.architecture or "Unknown"))
        )
    )
    parts.append(_section("ISA", _roff_escape(", ".join(record.isa) or "Unknown")))
    parts.append(
        _section(
            "OPERANDS", _roff_escape("\n".join(record.operands) or "No operand details available.")
        )
    )
    parts.append(
        _section("INTRINSICS", _roff_escape(", ".join(record.linked_intrinsics) or "None linked"))
    )
    parts.append(
        _section(
            "PERFORMANCE DETAILS",
            _roff_escape("\n".join(_metric_lines(record)) or "No performance metrics available."),
        )
    )
    return "".join(parts)


def write_manpages(
    catalog: Catalog,
    man_dir: Path,
    on_progress: Callable[[int, int], None] | None = None,
) -> None:
    section_dir = man_dir / "man7"
    section_dir.mkdir(parents=True, exist_ok=True)
    index = build_intrinsic_instruction_index(catalog)
    intrinsics = merge_intrinsic_rows(catalog.intrinsics)
    total = len(intrinsics) + len(catalog.instructions)
    done = 0
    for intrinsic in intrinsics:
        linked = index.get(intrinsic.name, [])
        (section_dir / f"{intrinsic.name}.7").write_text(intrinsic_page(intrinsic, catalog, linked))
        done += 1
        if on_progress is not None:
            on_progress(done, total)
    seen: set[str] = set()
    for instruction in catalog.instructions:
        page = instruction_page(instruction)
        stem = f"instruction-{record_slug(instruction.architecture)}-{record_slug(instruction.key)}"
        (section_dir / f"{_safe_page_name(stem)}.7").write_text(page)
        stem = f"{record_slug(instruction.architecture)}-{instruction.mnemonic}"
        if stem not in seen:  # the first form gets the short names, as in `isa man`
            seen.add(stem)
            (section_dir / f"{_safe_page_name(stem)}.7").write_text(page)
            if instruction.architecture == "x86":
                (section_dir / f"{_safe_page_name(instruction.mnemonic)}.7").write_text(page)
        done += 1
        if on_progress is not None:
            on_progress(done, total)


def record_slug(value: str) -> str:
    return "".join(char.lower() if char.isalnum() else "-" for char in value).strip("-")


def _safe_page_name(value: str) -> str:
    """File name with unsafe characters mapped to "-" and a length cap.

    PTX keys can carry "::" and run past the 255-byte file-name limit; the
    digest suffix keeps long names unique. Short safe names pass through
    unchanged.
    """
    safe = "".join(char if char.isalnum() or char in "._-" else "-" for char in value)
    if len(safe) <= 200:
        return safe
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:8]
    return f"{safe[:200]}-{digest}"
