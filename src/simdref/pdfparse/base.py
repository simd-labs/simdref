"""Base PDF section extractor using font sizes.

Detects section headings by font size and accumulates body text under each
heading. ISA-specific modules configure the size thresholds and heading
patterns.
"""

from __future__ import annotations

LineTuple = tuple[float, float, float, str]

# Private-use characters of the Symbol font: a space and the angle brackets.
SYMBOL_FONT = str.maketrans({"\uf020": " ", "\uf0e1": "\u27e8", "\uf0f1": "\u27e9"})


def extract_sections_from_lines(
    lines: list[LineTuple],
    heading_min_size: float,
    body_max_size: float,
    known_headings: frozenset[str] | set[str] | None = None,
) -> dict[str, list[tuple[float, str]]]:
    """Extract named sections from pre-grouped PDF line tuples."""
    sections: dict[str, list[tuple[float, str]]] = {}
    current_heading: str | None = None
    body_parts: list[tuple[float, str]] = []

    for _top, size, line_x0, text in lines:
        if known_headings is not None:
            is_heading = text.lower().strip() in known_headings
        else:
            is_heading = size >= heading_min_size
        if is_heading:
            if current_heading is not None and body_parts:
                sections[current_heading] = body_parts
            current_heading = text
            body_parts = []
        elif current_heading is not None and (known_headings or size <= body_max_size):
            body_parts.append((line_x0, text))

    if current_heading is not None and body_parts:
        sections[current_heading] = body_parts

    return sections
