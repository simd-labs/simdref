"""Terminal display and formatting for simdref CLI output.

This module owns the shared :class:`~rich.console.Console` instance and all
functions that render intrinsics, instructions, performance tables, and ISA
metadata to the terminal.  The CLI command handlers in :mod:`simdref.cli`
delegate to these functions for all Rich-based output.
"""

from __future__ import annotations

import json
import urllib.parse
from typing import TYPE_CHECKING

from rich.console import Console, ConsoleOptions, Group, RenderResult
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

from simdref.perf import (
    best_latency_labeled,
    latency_cycle_values,
    latency_pair_text,
    BRANCH_DEPENDS,
    branch_note,
    perf_row_values,
    variant_perf_summary,
)
from simdref.pdfrefs import normalize_pdf_refs, pdf_ref_label
from simdref.perf_sources.merge import (
    SOURCE_UOPS_INFO,
    _FIELD_SOURCE_KEYS,
    borrowed_field_sources,
    slot_kind,
)
from simdref.queries import linked_instruction_records
from simdref.search import _normalize_text
from simdref.urls import canonical_url

if TYPE_CHECKING:
    import sqlite3

    from simdref.models import Catalog, InstructionRecord, IntrinsicRecord
    from simdref.search import SearchResult

console = Console()

# ---------------------------------------------------------------------------
# Microarchitecture constants
# ---------------------------------------------------------------------------

UARCH_ORDER = [
    "ARL-P",
    "ARL-E",
    "MTL-P",
    "MTL-E",
    "EMR",
    "ADL-P",
    "ADL-E",
    "RKL",
    "TGL",
    "ICL",
    "CLX",
    "CNL",
    "SKX",
    "CFL",
    "KBL",
    "SKL",
    "BDW",
    "HSW",
    "IVB",
    "SNB",
    "ZEN5",
    "ZEN4",
    "ZEN3",
    "ZEN2",
    "ZEN+",
]

UARCH_LABELS: dict[str, tuple[str, str]] = {
    "ARL-P": ("Arrow Lake-P", "2024"),
    "ARL-E": ("Arrow Lake-E", "2024"),
    "MTL-P": ("Meteor Lake-P", "2023"),
    "MTL-E": ("Meteor Lake-E", "2023"),
    "EMR": ("Emerald Rapids", "2023"),
    "ADL-P": ("Alder Lake-P", "2021"),
    "ADL-E": ("Alder Lake-E", "2021"),
    "RKL": ("Rocket Lake", "2021"),
    "TGL": ("Tiger Lake", "2020"),
    "ICL": ("Ice Lake", "2019"),
    "CLX": ("Cascade Lake", "2019"),
    "CNL": ("Cannon Lake", "2018"),
    "SKX": ("Skylake-X", "2017"),
    "CFL": ("Coffee Lake", "2017"),
    "KBL": ("Kaby Lake", "2016"),
    "SKL": ("Skylake", "2015"),
    "BDW": ("Broadwell", "2014"),
    "HSW": ("Haswell", "2013"),
    "IVB": ("Ivy Bridge", "2012"),
    "SNB": ("Sandy Bridge", "2011"),
    "ZEN5": ("Zen 5", "2024"),
    "ZEN4": ("Zen 4", "2022"),
    "ZEN3": ("Zen 3", "2020"),
    "ZEN2": ("Zen 2", "2019"),
    "ZEN+": ("Zen+", "2018"),
    "AMT": ("Atom", "2012"),
    "BNL": ("Bonnell", "2008"),
    "CON": ("Conroe", "2006"),
    "GLM": ("Goldmont", "2016"),
    "GLP": ("Goldmont Plus", "2017"),
    "NHM": ("Nehalem", "2008"),
    "TRM": ("Tremont", "2019"),
    "WOL": ("Wolfdale", "2007"),
    "WSM": ("Westmere", "2010"),
}

# ISA chronological ordering for sort keys.
ISA_CHRONOLOGY: dict[str, tuple[int, int]] = {
    "I86": (0, 0),
    "MMX": (1, 0),
    "SSE": (2, 0),
    "SSE2": (2, 1),
    "SSE3": (2, 2),
    "SSSE3": (2, 3),
    "SSE4A": (2, 4),
    "SSE4.1": (2, 5),
    "SSE4.2": (2, 6),
    "AES": (2, 7),
    "PCLMULQDQ": (2, 8),
    "F16C": (3, 0),
    "FMA": (3, 1),
    "AVX": (4, 0),
    "NEON": (4, 1),
    "AVX2": (5, 0),
    "AVX512F": (6, 0),
    "AVX512DQ": (6, 1),
    "AVX512IFMA": (6, 2),
    "AVX512PF": (6, 3),
    "AVX512ER": (6, 4),
    "AVX512CD": (6, 5),
    "AVX512BW": (6, 6),
    "AVX512VL": (6, 7),
    "AVX512VBMI": (6, 8),
    "AVX512VBMI2": (6, 9),
    "AVX512VNNI": (6, 10),
    "AVX512BITALG": (6, 11),
    "AVX512VPOPCNTDQ": (6, 12),
    "AVX5124VNNIW": (6, 13),
    "AVX5124FMAPS": (6, 14),
    "AVX512VP2INTERSECT": (6, 15),
    "AVX512BF16": (6, 16),
    "AVX512FP16": (6, 99),
    "AVX10": (7, 0),
    "AMX": (7, 0),
    "SVE": (8, 0),
    "SVE2": (8, 1),
    "V": (8, 2),
    "ZVE": (8, 3),
    "ZV": (8, 4),
    "APX": (9, 0),
}

_ISA_PREFIXES_BY_LEN = sorted(ISA_CHRONOLOGY.items(), key=lambda kv: len(kv[0]), reverse=True)

# ISA family/sub-ISA constants live in simdref.filters (single source of truth).
# Re-exported here for back-compat with TUI, web export, and external callers.
from simdref.filters import (  # noqa: E402  (re-export)
    DEFAULT_ENABLED_ISAS,
    DEFAULT_SUBS,
    FAMILY_SUB_ORDER,
    ISA_FAMILY_ORDER,
    PRESET_ONLY_FAMILIES,
)

X86_BASE_ISAS: frozenset[str] = frozenset(
    {
        "I86",
        "I186",
        "I286",
        "I386",
        "I486",
        "I586",
        "X87",
        "CMOV",
        # The scalar part of the psABI levels v1 to v3, in Intel and XED names.
        "I286PROTECTED",
        "I286REAL",
        "I486REAL",
        "PENTIUMREAL",
        "PPRO",
        "FATNOP",
        "FCMOV",
        "FCOMI",
        "FXSR",
        "FXSAVE",
        "FXSAVE64",
        "PAUSE",
        "LONGMODE",
        "CMPXCHG16B",
        "LAHF",
        "POPCNT",
        "LZCNT",
        "MOVBE",
        "ADOXADCX",
    }
)

# The features of the Arm A64 base instruction rows.
ARM_BASE_ISAS: frozenset[str] = frozenset(
    {
        "A64",
        "AARCH64",
        "ASMV8P2",
        "BRBE",
        "CMPBR",
        "GCIE",
        "GCS",
        "ITE",
        "LSE",
        "LSUI",
        "MTE",
        "RMEGPC3",
        "S1POE2",
        "SPECRES",
        "SPECRES2",
        "SYSINSTR128",
    }
)

# ---------------------------------------------------------------------------
# Microarchitecture helpers
# ---------------------------------------------------------------------------


def uarch_sort_key(name: str) -> tuple[int, str]:
    """Sort key that places known architectures in chronological order."""
    try:
        return (UARCH_ORDER.index(name), name)
    except ValueError:
        return (len(UARCH_ORDER), name)


def _uarch_display_mode() -> str:
    width = console.size.width
    if width >= 145:
        return "full"
    if width >= 115:
        return "year"
    return "short"


def display_uarch(name: str, mode: str | None = None) -> str:
    """Format a microarchitecture code for display."""
    if not name:
        return "-"
    mode = mode or _uarch_display_mode()
    label = UARCH_LABELS.get(name)
    if label is None:
        return name
    full_name, year = label
    if mode == "full":
        return f"{full_name} ({year})"
    if mode == "year":
        return f"{name} ({year})"
    return name


def _uarch_display_mode_for_table(rows: list[dict], columns: list[str], width: int) -> str:
    available = width - 4
    for column in columns:
        if column == "uarch":
            continue
        header = _GENERIC_TABLE_LABEL_MAP.get(column, column)
        max_cell = max(len(str(row.get(column, "-"))) for row in rows)
        available -= min(max(len(header), max_cell), 22) + 3
    for mode in ("full", "year"):
        if available >= max(len(display_uarch(str(row["uarch"]), mode=mode)) for row in rows) + 2:
            return mode
    return "short"


def _column_width_budget(
    rows: list[dict], columns: list[str], uarch_mode: str, width: int
) -> dict[str, int]:
    """Compute column widths that fit *width*.

    A core name is never cut: ``cor…`` names no core. The headers wrap first,
    then the ports shrink. When that does not fit, the result leaves out the
    ports, then the source of a value.
    """
    desired: dict[str, int] = {}
    minimum: dict[str, int] = {}
    for column in columns:
        header = _GENERIC_TABLE_LABEL_MAP.get(column, column)
        cells = [str(row.get(column, "-")) for row in rows]
        if column == "uarch":
            cells = [display_uarch(cell, mode=uarch_mode) for cell in cells]
            desired[column] = minimum[column] = max(map(len, [header, *cells]))
            continue
        ports = column == "ports"
        desired[column] = min(34 if ports else 22, max(map(len, [header, *cells])))
        minimum[column] = min(10 if ports else 12, max(map(len, [*header.split(), *cells])))

    # Each column has a border and two spaces of padding, the table one more border.
    for optional in (
        ("ports", "ports_source"),
        ("uops_source",),
        ("cpi_source",),
        ("latency_source",),
    ):
        if sum(minimum[column] + 3 for column in desired) + 1 > width:
            desired = {c: size for c, size in desired.items() if c not in optional}

    widths = dict(desired)
    deficit = sum(size + 3 for size in widths.values()) + 1 - width
    for column in [*(c for c in widths if c != "ports"), "ports"]:
        if column in widths and deficit > 0:
            cut = min(deficit, widths[column] - minimum[column])
            widths[column] -= cut
            deficit -= cut
    return widths


# ---------------------------------------------------------------------------
# ISA display helpers
# ---------------------------------------------------------------------------


def strip_leading_tags(text: str) -> str:
    """Remove the leading display-only ``{tag}`` decorators from a form."""
    i = 0
    while True:
        j = i
        while j < len(text) and text[j].isspace():
            j += 1
        k = text.find("}", j + 1)
        if text[j : j + 1] != "{" or k <= j + 1:
            # a matched run also eats the whitespace after its last tag
            return text[j:] if i else text
        i = k + 1


def strip_instruction_decorators(text: str) -> str:
    """Remove display-only leading decorators and EVEX suffix markers."""
    return strip_leading_tags(text or "").replace("_EVEX", "").strip()


def display_isa(values: list[str]) -> str:
    """Normalize and deduplicate ISA extension names for display."""

    def normalize_token(value: str) -> str:
        # Strip width and scalar suffixes.
        base = value
        for suffix in ("_128", "_256", "_512", "_SCALAR"):
            if base.endswith(suffix):
                base = base[: -len(suffix)]
        upper = base.upper()
        if upper in {"ADV_SIMD", "ADVSIMD", "NEON"}:
            return "NEON"
        if upper.startswith("SVE2"):
            return "SVE2"
        if upper.startswith("SVE"):
            return "SVE"
        if upper == "AARCH64":
            return "AArch64"
        if upper.startswith("AVX10_"):
            parts = base.split("_")
            if len(parts) >= 2:
                version = parts[1]
                suffix_str = " ".join(parts[2:]) if len(parts) > 2 else ""
                return f"AVX10.{version}{(' ' + suffix_str) if suffix_str else ''}"
        if upper.startswith("AVX512"):
            tail = base[len("AVX512") :]
            if tail.startswith("_"):
                return f"AVX512 {tail[1:].replace('_', ' ')}"
            return f"AVX512{tail}"
        if upper.startswith("AMX_"):
            return f"AMX-{base.split('_', 1)[1].replace('_', '-')}"
        return base

    rendered: list[str] = []
    seen: set[str] = set()
    for value in values:
        normalized = normalize_token(value)
        if normalized not in seen:
            seen.add(normalized)
            rendered.append(normalized)
    return ", ".join(rendered) or "-"


def display_architecture(architecture: str) -> str:
    return {
        "x86": "x86",
        "arm": "Arm",
        "riscv": "RISC-V",
        "cuda": "CUDA",
    }.get((architecture or "").lower(), architecture or "-")


def normalize_isa_token(isa: str) -> str:
    """Normalize ISA tokens for family and sub-ISA matching."""
    return isa.upper().replace(" ", "").replace("-", "").replace("_", "").replace(".", "")


def _is_riscv_isa(isa: str) -> bool:
    """Whether a raw token follows the RISC-V extension naming.

    One capital letter, or ``Z``/``S`` and lower case ("Zba", "Svinval").
    No other architecture of the catalog writes such a token.
    """
    if len(isa) == 1:
        return isa in "IEMAFDQCBHSV"
    return isa[:1] in ("Z", "S") and isa[1:].islower()


def isa_family(isa: str) -> str:
    """Map a single ISA token to its high-level family."""
    d = normalize_isa_token(display_isa([isa]) or isa)
    if not d or d == "-":
        return "Other"
    if d in X86_BASE_ISAS or d.startswith("BMI") or d in ("ADX", "AES", "PCLMULQDQ", "CRC32"):
        return "x86"
    if d == "SVML":
        return "SVML"
    if d in ARM_BASE_ISAS or d == "NEON" or d.startswith(("SVE", "SME")):
        return "Arm"
    if _is_riscv_isa(isa) or d == "V" or d.startswith(("RV", "ZV")):
        return "RISC-V"
    if d == "PTX":
        return "PTX"
    if d == "CUDA":
        return "CUDA"
    if d.startswith("APX"):
        return "APX"
    if d.startswith("AMX"):
        return "AMX"
    if d.startswith("AVX10"):
        return "AVX10"
    if d.startswith("AVX512") or d in ("VAES", "VPCLMULQDQ", "GFNI"):
        return "AVX-512"
    if (
        d in ("AVX", "AVX2", "AVX2GATHER")
        or d.startswith("AVX")
        or d in ("FMA", "FMA4", "F16C", "XOP")
    ):
        return "AVX"
    if d.startswith("SSE") or d.startswith("SSSE"):
        return "SSE"
    if d.startswith("MMX") or d in ("3DNOW", "PENTIUMMMX"):
        return "MMX"
    return "Other"


def isa_families(values: list[str]) -> list[str]:
    """Deduplicated ISA families for a list of ISA tokens."""
    seen: set[str] = set()
    families: list[str] = []
    for value in values:
        family = isa_family(value)
        if family and family not in seen:
            seen.add(family)
            families.append(family)
    return families


def isa_to_sub_isa(raw_isa: str) -> str | None:
    """Map a raw ISA token to its configured family sub-ISA.

    Longest matching sub wins so that ``SSE2``/``SSE4.1`` don't collapse
    to ``SSE`` just because SSE appears earlier in FAMILY_SUB_ORDER.
    """
    family = isa_family(raw_isa)
    subs = FAMILY_SUB_ORDER.get(family)
    if not subs:
        return None
    normalized = normalize_isa_token(display_isa([raw_isa]) or raw_isa)
    # Exact match first, then longest-prefix match.
    for sub in subs:
        if normalize_isa_token(sub) == normalized:
            return sub
    best: str | None = None
    best_len = -1
    for sub in subs:
        candidate = normalize_isa_token(sub)
        if normalized.startswith(candidate) and len(candidate) > best_len:
            best = sub
            best_len = len(candidate)
    return best


def isa_subs(values: list[str]) -> list[str]:
    """Deduplicated sub-ISAs of a list of ISA tokens.

    An Arm or RISC-V base token (``A64``, ``Zba``) has no sub-ISA of its own.
    Each core of the family executes it, so it belongs to all of them.
    """
    subs: list[str] = []
    for value in values:
        sub = isa_to_sub_isa(value)
        if sub:
            subs.append(sub)
        elif (family := isa_family(value)) in ("Arm", "RISC-V"):
            subs.extend(FAMILY_SUB_ORDER[family])
    return list(dict.fromkeys(subs))


def isa_sort_key(values: list[str]) -> tuple[int, int, str]:
    """Chronological sort key for a list of ISA extensions."""
    display = display_isa(values)
    normalized_values = [display_isa([v]).upper() for v in values] or [display.upper()]

    def isa_rank(value: str) -> tuple[int, int]:
        compact = value.replace(" ", "")
        for prefix, rank in _ISA_PREFIXES_BY_LEN:
            if compact.startswith(prefix):
                return rank
        for family in ("AVX10", "AMX", "APX"):
            if compact.startswith(family):
                return ISA_CHRONOLOGY[family]
        return (8, 0)

    return min((isa_rank(v) for v in normalized_values), default=(8, 0)) + (display,)


def is_apx_isa(values: list[str]) -> bool:
    return display_isa(values).upper().startswith("APX")


def is_fp16_or_bf16_isa(values: list[str]) -> bool:
    display = display_isa(values).upper()
    return "FP16" in display or "BF16" in display


def isa_visible(values: list[str], show_fp16: bool = False) -> bool:
    """Whether an ISA variant should be shown (hides APX and optionally FP16/BF16)."""
    if is_apx_isa(values):
        return False
    if not show_fp16 and is_fp16_or_bf16_isa(values):
        return False
    return True


# ---------------------------------------------------------------------------
# Instruction text helpers
# ---------------------------------------------------------------------------


_WEB_APP_URL = "https://simdref.diamondinoia.com"


def web_deep_link(kind: str, key: str) -> str:
    """Deep link into the simdref web app for a record key."""
    # Match the web app's encodeURIComponent(entry.key): parens stay literal.
    return f"{_WEB_APP_URL}/#{urllib.parse.quote(str(key), safe='()')}"


def instruction_markdown(item, conn=None) -> str:
    """Render the full instruction page as Markdown (hover docs, exports).

    Carries the same data as :func:`render_instruction` prints to the
    terminal: metadata, every description section, the intrinsic mapping
    and the per-microarchitecture performance table, plus reference URLs.
    """
    lines = [f"```asm\n{display_instruction_title(item)}\n```"]
    lines.append(f"**isa.** {display_isa(item.isa)}")
    # The web app keys an entry by db_key. A display-key link opens no
    # detail page. It fills the query box instead.
    link = f"[simdref]({web_deep_link('instruction', item.db_key)})"
    rows = instruction_metadata_rows(item)
    for key, value in rows:
        if key != "isa":
            # Escaping a URL would break the editor's autolink.
            row = f"**{key}.** {value if value.startswith('http') else _md_escape(value)}"
            lines.append(f"{row} | {link}" if key == "url" else row)
    if not any(key == "url" for key, _ in rows):
        lines.append(link)
    if item.description:
        # The record keeps the doc page order, the same order the web renders.
        for section, body in item.description.items():
            lines.append(_section_markdown(section, body))
    if item.linked_intrinsics:
        lines.append(
            "## instruction to intrinsic mapping\n\n"
            + "\n".join(f"- `{name}`" for name in item.linked_intrinsics)
        )
    measurements = measurement_rows(item)
    lines.extend(_perf_markdown_lines(measurements))
    if note := _branch_line(measurements):
        lines.append(note)
    lines.extend(_latency_pair_hover_lines(item))
    return "\n\n".join(lines)


def _latency_pair_hover_lines(item) -> list[str]:
    """One short hover line with the latency of each operand pair.

    Uses the core that supplied the best displayed latency; when that core
    has no pair data, uses the first core that has. A record without pair
    data adds no line at all.
    """
    best = best_latency_labeled(item.arch_details, operands=item.operand_details).core
    for core in (best, *item.arch_details):
        text = latency_pair_text(item.arch_details.get(core, {}), item.operand_details)
        if text:
            return [f"**lat pairs ({core}).** {text}"]
    return []


_MD_MARKDOWN_CHARS = frozenset("\\`*_[]<>|#~")


def _md_escape(text: str) -> str:
    """Show Markdown control characters in catalog text as literal text."""
    return "".join(f"\\{ch}" if ch in _MD_MARKDOWN_CHARS else ch for ch in text)


def _split_paragraphs(text: str) -> list[str]:
    """Split at each blank-line separator: newline, spaces, closing newline."""
    parts: list[str] = []
    start = i = 0
    while i < len(text):
        if text[i] == "\n":
            j = i + 1
            while j < len(text) and text[j].isspace():
                j += 1
            # greedy close: the last newline of the whitespace run
            k = text.rfind("\n", i + 1, j)
            if k != -1:
                parts.append(text[start:i])
                start = i = k + 1
                continue
        i += 1
    parts.append(text[start:])
    return parts


def _section_markdown(title: str, body: str) -> str:
    """Code sections as fenced blocks, prose with the catalog line breaks kept."""
    lang = _section_lang(title)
    if lang:
        return f"## {title}\n\n```{lang}\n{body.strip()}\n```"
    paragraphs = _split_paragraphs(body.strip())
    text = "\n\n".join(
        "\\\n".join(_md_escape(line.strip()) for line in para.splitlines()) for para in paragraphs
    )
    return f"## {title}\n\n{text}"


def _perf_markdown_lines(rows: list[dict]) -> list[str]:
    """Markdown table for measurement rows, one section per source kind."""
    sections: list[str] = []
    for kind, group in split_perf_rows(rows):
        group = [row for row in group if row]
        columns = [
            column for column in _MEASUREMENT_PREFERRED_ORDER if any(column in row for row in group)
        ]
        if not columns:
            continue
        header = [_GENERIC_TABLE_LABEL_MAP.get(column, column) for column in columns]
        table = ["| " + " | ".join(header) + " |", "|" + "---|" * len(columns)]
        for row in sorted(group, key=lambda r: uarch_sort_key(r.get("uarch", ""))):
            cells = []
            for column in columns:
                value = row.get(column, "-")
                cells.append(
                    _md_escape(display_uarch(str(value)) if column == "uarch" else str(value))
                )
            table.append("| " + " | ".join(cells) + " |")
        sections.append(f"## {perf_panel_title(kind)}\n\n" + "\n".join(table))
    return sections


def instruction_query_text(item) -> str:
    """Build a clean query string from an instruction's form."""
    form = strip_instruction_decorators(item.form or "")
    name = strip_instruction_decorators(item.mnemonic or "")
    if "(" in form:
        form_name = form.split("(", 1)[0].strip()
        if form_name:
            name = form_name
            form = form[len(form_name) :].strip()
    elif form.casefold().startswith(item.mnemonic.casefold()):
        form = form[len(item.mnemonic) :].strip()
    if form.startswith("(") and form.endswith(")"):
        form = form[1:-1]
    tokens = "".join(" " if ch in ",()" else ch for ch in form).split()
    return " ".join([name, *tokens]).strip()


def display_instruction_form(form: str) -> str:
    return strip_instruction_decorators(form or "") or "-"


def display_instruction_title(item) -> str:
    return display_instruction_form(item.title)


def display_record_form(item) -> str:
    return display_instruction_form(item.metadata.get("syntax") or item.form)


def normalize_instruction_query(value: str) -> str:
    """Normalize an instruction query to lowercase alphanumeric tokens."""
    return _normalize_text(value)


def natural_query_sort_key(value: str) -> tuple[object, ...]:
    """Sort key that orders numbers numerically within text."""
    key: list[object] = []
    text = value.casefold()
    i = 0
    while i < len(text):
        j = i + 1
        if "a" <= text[i] <= "z":
            while j < len(text) and "a" <= text[j] <= "z":
                j += 1
            key.append((0, text[i:j]))
        elif text[i].isdecimal():
            while j < len(text) and text[j].isdecimal():
                j += 1
            key.append((1, int(text[i:j])))
        i = j
    return tuple(key)


def instruction_variant_items(items):
    """Sort instruction variants by ISA chronology then natural form order."""
    return sorted(
        items,
        key=lambda item: (
            isa_sort_key(item.isa),
            natural_query_sort_key(instruction_query_text(item)),
            item.key,
        ),
    )


# ---------------------------------------------------------------------------
# Row extraction helpers
# ---------------------------------------------------------------------------


def measurement_rows(item) -> list[dict]:
    """Extract per-microarchitecture measurement rows from an instruction.

    Each row carries a ``source`` column (``measured`` / ``modeled``) so
    downstream renderers can show provenance without re-reading the
    ``arch_details`` entry. ``source_tool`` labels the row's owner; a
    borrowed field carries its own ``<field>_source`` label next to its
    value, so a filled latency never reads as the ports' source (#65).
    """
    rows: list[dict] = []
    for arch, details in item.arch_details.items():
        measurement = details.get("measurement") or {}
        if measurement:
            row = {"uarch": arch, **measurement}
            lat, cpi = perf_row_values(details, item.operand_details)
            if lat != "-":
                row["latency"] = lat
            if cpi != "-" and "TP_loop" not in row:
                # Fall back to TP so the CPI column shows it.
                row["TP_loop"] = cpi
            row["source"] = slot_kind(details)
            # Per-row source label. Entries without a stored source are
            # uops.info rows, the same default merge._entry_rank uses.
            row["source_tool"] = details.get("source") or SOURCE_UOPS_INFO
            row.update(borrowed_field_sources(details))
            if note := branch_note(item, [arch]):
                row["branch_cost"] = note  # perf_panel shows it, it is no column
            # The version and citation keys ride along for the footnote;
            # the exclude set keeps them out of the table columns.
            for stored, key in (
                ("source_version", "source_version"),
                ("citation_url", "citation_url"),
            ):
                if details.get(stored):
                    row[key] = details[stored]
            rows.append(row)
    return rows


def doc_rows(item) -> list[dict]:
    rows: list[dict] = []
    for arch, details in item.arch_details.items():
        doc = details.get("doc") or {}
        if doc:
            rows.append({"uarch": arch, **doc})
    return rows


def iaca_rows(item) -> list[dict]:
    rows: list[dict] = []
    for arch, details in item.arch_details.items():
        for iaca in details.get("iaca") or []:
            rows.append({"uarch": arch, **iaca})
    return rows


def latency_rows(item) -> list[dict]:
    rows: list[dict] = []
    for arch, details in item.arch_details.items():
        values = latency_cycle_values(details.get("latencies") or [])
        if values:
            rows.append({"uarch": arch, "cycles": ", ".join(values)})
    return rows


# ---------------------------------------------------------------------------
# Rich table printing
# ---------------------------------------------------------------------------

_GENERIC_TABLE_LABEL_MAP = {
    "uarch": "microarch",
    "source_tool": "src",
    "latency": "LAT",
    "latency_source": "lat src",
    "TP_loop": "CPI",
    "cpi_source": "cpi src",
    "TP_unrolled": "CPI unroll",
    "TP_ports": "CPI ports",
    "TP": "CPI",
    "TP_no_interiteration": "cycle/instr (no interiteration)",
    "kind": "op",
    "latency_pairs": "LAT per pair",
    "uops_source": "uops src",
    "ports_source": "ports src",
}


_PERF_PANEL_ORDER = ("measured", "modeled")
_PERF_PANEL_TITLES = {
    "measured": "perf (measured)",
    "modeled": "perf (modeled)",
}
_PERF_PANEL_BORDER = {
    "measured": "green",
    "modeled": "yellow",
}


def split_perf_rows(rows: list[dict]) -> list[tuple[str, list[dict]]]:
    """Group measurement rows by ``source`` kind in a stable order.

    Returns ``[(kind, rows), ...]`` with measured first, then modeled, so
    callers can render one panel per kind without re-sorting. Rows
    missing a ``source`` field fall under ``"measured"`` for back-compat
    with older arch_details entries.
    """
    buckets: dict[str, list[dict]] = {}
    for row in rows:
        kind = row.get("source") or "measured"
        buckets.setdefault(kind, []).append(row)
    ordered = [(k, buckets[k]) for k in _PERF_PANEL_ORDER if k in buckets]
    # Any unexpected kinds (e.g. a new source kind) appear after the
    # known ones, sorted for determinism.
    for kind in sorted(buckets):
        if kind not in _PERF_PANEL_ORDER:
            ordered.append((kind, buckets[kind]))
    return ordered


def perf_panel_title(kind: str) -> str:
    """Human-readable panel title for a given source kind."""
    return _PERF_PANEL_TITLES.get(kind, f"perf ({kind})")


def perf_panel_border(kind: str) -> str:
    """Rich border style that distinguishes measured from modeled panels."""
    return _PERF_PANEL_BORDER.get(kind, "green")


def add_literal_row(table: Table, *cells: object) -> None:
    """Add a row whose cells show as written: "[tu]" is not a Rich style tag."""
    table.add_row(*(Text(str(cell)) for cell in cells))


def field_table() -> Table:
    """A label and a value per row. A long link or name wraps and is never cut."""
    table = Table(show_header=False, box=None)
    table.add_column()
    table.add_column(overflow="fold")
    return table


class PerfTable:
    """One row per core, with the columns that fit the width at render time.

    The TUI builds its panels before it knows the width and keeps them through
    a resize.
    """

    def __init__(self, rows: list[dict], columns: list[str], border_style: str) -> None:
        self.rows = sorted(rows, key=lambda row: uarch_sort_key(row["uarch"]))
        self.columns = [column for column in columns if any(column in row for row in rows)]
        self.border_style = border_style

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        uarch_mode = _uarch_display_mode_for_table(self.rows, self.columns, options.max_width)
        widths = _column_width_budget(self.rows, self.columns, uarch_mode, options.max_width)
        table = Table(header_style=f"bold {self.border_style}", expand=True)
        for column, width in widths.items():
            table.add_column(
                _GENERIC_TABLE_LABEL_MAP.get(column, column),
                no_wrap=column in ("uarch", "ports"),
                width=width,
                overflow="ellipsis" if column == "ports" else "fold",
            )
        for row in self.rows:
            cells = {**row, "uarch": display_uarch(row["uarch"], mode=uarch_mode)}
            add_literal_row(table, *(cells.get(column, "-") for column in widths))
        yield table
        hidden = [_GENERIC_TABLE_LABEL_MAP.get(c, c) for c in self.columns if c not in widths]
        if hidden:
            yield Text(f"hidden, the terminal is too narrow: {', '.join(hidden)}", style="dim")


def _branch_line(rows: list[dict]) -> str:
    """What the numbers of a branch assume, "" for other instructions."""
    notes = {row["branch_cost"] for row in rows if "branch_cost" in row}
    # Cores without a number say nothing about the ones that have one.
    shown = sorted(notes - {BRANCH_DEPENDS}) or sorted(notes)
    return f"branch: {', '.join(shown)}" if shown else ""


def perf_panel(rows: list[dict], kind: str) -> Panel:
    """The timings of one source kind (measured or modeled)."""
    border = perf_panel_border(kind)
    body = PerfTable(rows, _MEASUREMENT_PREFERRED_ORDER, border)
    if note := _branch_line(rows):
        body = Group(body, Text(note, style="dim"))
    return Panel(body, title=perf_panel_title(kind), border_style=border)


def latency_pair_panel(rows: list[dict], kind: str) -> Panel:
    """The latency per operand pair of one source kind."""
    border = perf_panel_border(kind)
    table = PerfTable(rows, ["uarch", "latency_pairs"], border)
    return Panel(table, title=f"latency per operand pair ({kind})", border_style=border)


def provenance_lines(rows: list[dict]) -> list[str]:
    """One ``name version url`` line per distinct perf source in *rows*.

    Rows without a ``source_tool`` add no line, so a record that lacks the
    fields renders no footnote label. A borrowed field names its donor
    too, without a version or url of its own.
    """
    parts: dict[str, tuple[str, str]] = {}
    for row in rows:
        name = row.get("source_tool")
        if name and name not in parts:
            parts[name] = (row.get("source_version", ""), row.get("citation_url", ""))
        for key in _FIELD_SOURCE_KEYS.values():
            name = row.get(key)
            if name and name not in parts:
                parts[name] = ("", "")
    return [
        " ".join(part for part in (name, *versions) if part) for name, versions in parts.items()
    ]


def print_perf_tables(rows: list[dict]) -> None:
    """Render one Rich panel per source kind (measured vs modeled).

    Splits *rows* on the ``source`` column and prints each group as its
    own table with a distinct title and border — no ``source`` column
    inside the table itself, since the panel header already names it.
    """
    for kind, group in split_perf_rows(rows):
        console.print(perf_panel(group, kind))
        for line in provenance_lines(group):
            # soft_wrap keeps the citation url in one piece for copying.
            console.print(console.highlighter(Text(f"  {line}", style="dim")), soft_wrap=True)


def latency_pair_rows(item) -> list[dict]:
    """Pair-detail rows: one per microarchitecture that carries latency pairs.

    Rows that have no pair data are absent, so a record without the field
    renders nothing (no empty pair label).
    """
    rows: list[dict] = []
    for arch, details in item.arch_details.items():
        text = latency_pair_text(details, item.operand_details)
        if not text:
            continue
        rows.append(
            {
                "uarch": arch,
                "latency_pairs": text,
                "source": details.get("source_kind") or "measured",
            }
        )
    return rows


def print_latency_pair_tables(item) -> None:
    """Render the per-operand-pair latency under the perf tables.

    One panel per source kind, matching print_perf_tables. Pairs are the
    uops.info start_op -> target_op cycle bounds with the ``<=``
    upper-bound mark and the same-register latency when the row has it.
    """
    for kind, group in split_perf_rows(latency_pair_rows(item)):
        console.print(latency_pair_panel(group, kind))


def operand_panel(item) -> Panel:
    """The operand details of an instruction form."""
    table = Table(header_style="bold blue")
    table.add_column("idx", width=4)
    table.add_column("rw", width=4)
    table.add_column("type", width=8)
    table.add_column("width", width=6)
    table.add_column("xtype", width=8)
    table.add_column("name", width=10)
    table.add_column("flags", overflow="fold")
    for operand in item.operand_details:
        rw = "".join(flag for flag in ("r", "w") if operand.get(flag) == "1")
        add_literal_row(
            table,
            operand.get("idx", "-"),
            rw or "-",
            operand.get("type", "-"),
            operand.get("width", "-"),
            operand.get("xtype", "-"),
            operand.get("name", "-"),
            operand_flags_text(operand) or "-",
        )
    return Panel(table, title="operands", border_style="blue")


def print_mapping(kind, catalog, item, conn=None) -> None:
    """Show which instructions implement an intrinsic, or which intrinsics use an instruction."""
    if kind == "instruction":
        rows = [
            (
                display_instruction_title(instr),
                display_architecture(instr.architecture),
                instr.summary or "-",
                ", ".join(instr.isa) or "-",
            )
            for instr in linked_instruction_records(catalog, item, conn=conn)
        ]
    else:
        from simdref.storage import load_intrinsic_from_db
        from simdref.search import find_intrinsic

        rows = []
        for name in item.linked_intrinsics:
            intrinsic = (
                load_intrinsic_from_db(conn, name)
                if conn is not None
                else find_intrinsic(catalog, name)
            )
            if intrinsic is None:
                rows.append((name, "-", "-", "-"))
                continue
            rows.append(
                (
                    intrinsic.signature or intrinsic.name,
                    display_architecture(intrinsic.architecture),
                    intrinsic.description or "-",
                    ", ".join(intrinsic.isa) or "-",
                )
            )
    if not rows:
        return
    table = Table(header_style="bold cyan")
    table.add_column(kind, style="cyan", overflow="fold")
    table.add_column("arch", width=6)
    table.add_column("summary", overflow="fold")
    table.add_column("isa", width=12, overflow="fold")
    for row in rows:
        add_literal_row(table, *row)
    console.print(table)


_MEASUREMENT_PREFERRED_ORDER = [
    "uarch",
    "source_tool",
    "latency",
    "latency_source",
    "TP_loop",
    "cpi_source",
    "TP_ports",
    "uops",
    "uops_source",
    "ports",
    "ports_source",
    "kind",
]


def print_instruction_metadata(item) -> None:
    table = field_table()
    for key, value in instruction_metadata_rows(item):
        add_literal_row(table, key, value)
    console.print(Panel(table, title="instruction metadata", border_style="magenta"))


def operand_flags_text(operand: dict[str, str]) -> str:
    """uops.info flag reads/writes and the suppressed mark for one operand."""
    parts = [
        f"{key[5:]} {value}"
        for key, value in sorted(operand.items())
        if key.startswith("flag_") and value
    ]
    if operand.get("suppressed") == "1":
        parts.append("suppressed")
    return "; ".join(parts)


def category_display_text(item) -> str:
    """Intel category with the subcategory in front, for the metadata panel."""
    if item.subcategory:
        return f"{item.subcategory} / {item.category}" if item.category else item.subcategory
    return item.category or "-"


def instruction_metadata_rows(item) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = [("summary", item.summary or "-")]
    url = item.metadata.get("url", "")
    if url:
        rows.append(("url", canonical_url(url)))
    if item.metadata.get("url-ref"):
        rows.append(("reference", canonical_url(item.metadata["url-ref"])))
    for ref in normalize_pdf_refs(getattr(item, "pdf_refs", []), item.metadata):
        url = ref.get("url", "")
        label = ref.get("label", "pdf").lower()
        page_label = pdf_ref_label(ref)
        if page_label.casefold() != (ref.get("label", "") or "").casefold():
            rows.append((label, f"{url} [{page_label}]"))
        else:
            rows.append((label, url))
    if item.metadata.get("extension"):
        rows.append(("isa", item.metadata["extension"]))
    if item.metadata.get("category"):
        rows.append(("category", item.metadata["category"]))
    if item.metadata.get("cpl"):
        rows.append(("cpl", item.metadata["cpl"]))
    for key in ("masking", "policy", "tail_policy", "mask_policy"):
        if item.metadata.get(key):
            rows.append((key, item.metadata[key]))
    return rows


# Sections that are always shown expanded.
_EXPANDED_SECTIONS: set[str] = {
    "Opcode & Modes",
    "Operand Encoding",
    "Alias",
    "Encoding",
    "Operands",
    "Required features",
}

# Syntax language per code section.
_CODE_SECTION_LANG = {
    "Operation": "asm",
    "ACLE Operation": "asm",
    "Encoding": "text",
    "Intrinsic Equivalents": "c",
    "Header definition": "c",
}


def _section_lang(title: str) -> str | None:
    """Syntax language of a code section. "Operation of X" is one too."""
    return _CODE_SECTION_LANG.get("Operation" if title.startswith("Operation of ") else title)


def doc_math_fields(item) -> set[str]:
    """Section names whose stored text is TeX math source."""
    return {name for name, text in item.doc_sections.items() if "\\(" in text}


# C.1 doc_sources label and heading helpers (design D).

_NOTE_KIND_LABELS = {
    "note": "Note",
    "seealso": "See also",
    "hint": "Hint",
    "warning": "Warning",
}

# Inline run styles and code lexers for the C.1 block shape.
_RUN_STYLES = {"code": "bold cyan", "em": "italic", "strong": "bold"}
_CODE_LEXERS = {"cuda": "cpp", "c++": "cpp", "bash": "bash"}


def record_doc_sources(record) -> list[dict]:
    """The ordered C.1 ``doc_sources`` list of one record.

    Reads the ``doc_sources`` field first and falls back to the metadata
    payload, which can carry the list as JSON text.
    """
    sources = getattr(record, "doc_sources", None)
    if not sources:
        sources = (getattr(record, "metadata", None) or {}).get("doc_sources") or []
    if isinstance(sources, str):
        try:
            sources = json.loads(sources)
        except ValueError:
            return []
    return list(sources or [])


def doc_source_display(entry: dict) -> str:
    """Label of one doc_sources entry: the page title, else the source."""
    return str(entry.get("title") or entry.get("source", ""))


def doc_source_links(doc_sources: list[dict]) -> list[tuple[str, str]]:
    """Header source links: one per distinct URL, label first seen wins."""
    links: list[tuple[str, str]] = []
    seen: set[str] = set()
    for entry in doc_sources:
        url = str(entry.get("url", ""))
        if url in seen:
            continue
        seen.add(url)
        links.append((doc_source_display(entry), url))
    return links


def metadata_and_link_rows(item, doc_sources: list[dict]) -> list[tuple[str, str]]:
    """Header metadata rows plus link rows: each distinct URL shows once.

    The doc-source link row wins against a plain ``url`` metadata row of
    the same URL, so the kept row carries the source title label.
    """
    links = doc_source_links(doc_sources)
    linked = {canonical_url(url) for _, url in links}
    rows = [
        (key, value)
        for key, value in instruction_metadata_rows(item)
        if not (key == "url" and value in linked)
    ]
    rows.extend(links)
    return rows


def doc_group_title(entry: dict) -> str:
    """Group heading: the entry heading plus the page title, family mark."""
    label = doc_source_display(entry)
    heading = str(entry.get("heading", ""))
    title = f"{heading} ({label})" if heading else label
    return title + (" [family]" if entry.get("shared") else "")


def doc_section_title(entry: dict, section: dict) -> str:
    """Section heading inside a group. An empty heading reuses the group."""
    heading = section.get("heading", "")
    if not heading:
        return doc_group_title(entry)
    return heading + (" [family]" if section.get("shared") else "")


def doc_runs_text(text, runs=None):
    """One text field as Rich spans: the runs when present, else the text.

    A link run keeps its href in the span and shows the URL after the
    link text, because a terminal link is invisible without it.
    """
    from rich.style import Style
    from rich.text import Text

    out = Text()
    if not runs:
        out.append(str(text or ""))
        return out
    for run in runs:
        kind = str(run[0]) if run else "text"
        body = str(run[1]) if len(run) > 1 else ""
        if kind == "link":
            href = str(run[2]) if len(run) > 2 else ""
            out.append(body, style=Style(color="bright_blue", underline=True, link=href))
            if href:
                out.append(f" ({href})", style="dim")
        elif kind == "math":
            out.append(body)
        else:
            out.append(body, style=_RUN_STYLES.get(kind, ""))
    return out


def doc_list_parts(block: dict, lang: str, depth: int = 0) -> list:
    """Renderables of one list block: one line per item, nested blocks below.

    An item is a string or a dict with ``text``, ``runs`` and nested
    ``blocks``. Ordered lists number their items; every nested block
    indents one level more than its item. The item body sits in a
    two-column grid behind its marker, so a wrapped line keeps the
    marker's hanging indent.
    """
    from rich.padding import Padding
    from rich.table import Table
    from rich.text import Text

    def item_row(marker, body):
        grid = Table.grid(padding=0)
        grid.add_column(no_wrap=True)
        grid.add_column()
        grid.add_row(marker, body)
        return grid

    parts: list = []
    for index, item in enumerate(block.get("items") or []):
        if isinstance(item, dict):
            item_text, runs = item.get("text", ""), item.get("runs")
            nested = item.get("blocks") or []
        else:
            item_text, runs, nested = str(item), None, []
        marker = (
            f"{'  ' * (depth + 1)}{index + 1}. "
            if block.get("ordered")
            else f"{'  ' * (depth + 1)}- "
        )
        parts.append(item_row(Text(marker), doc_runs_text(item_text, runs)))
        for sub in nested:
            if sub.get("kind") == "list":
                parts.extend(doc_list_parts(sub, lang, depth + 1))
            else:
                parts.append(Padding(doc_block_renderable(sub, lang), (0, 0, 0, 2 * (depth + 2))))
    return parts


def doc_code_renderable(block: dict, lang: str):
    """One code block: the caption line above, then the code."""
    from rich.syntax import Syntax
    from rich.text import Text

    code = str(block.get("text", ""))
    block_lang = str(block.get("lang") or lang or "")
    if block_lang == "text":
        body = Text(code)
    elif block_lang == "ptx":
        # pygments is a transitive dep with no version floor here, and
        # older builds lack the PTX lexer, so look it up by name and fall
        # back to plain text when it is missing.
        from pygments.lexers import get_lexer_by_name
        from pygments.util import ClassNotFound

        try:
            get_lexer_by_name("ptx")
            body = Syntax(code, "ptx", theme="monokai", word_wrap=True)
        except ClassNotFound:
            body = Text(code)
    else:
        body = Syntax(
            code,
            _CODE_LEXERS.get(block_lang, block_lang),
            theme="monokai",
            word_wrap=True,
        )
    caption = block.get("caption")
    if not caption:
        return body
    from rich.console import Group

    return Group(Text(str(caption), style="bold"), body)


def doc_block_renderable(block: dict, lang: str = "c"):
    """One C.1 block as a Rich renderable (design D block rendering)."""
    from rich.console import Group
    from rich.text import Text

    kind = block.get("kind", "")
    if kind == "list":
        return Group(*doc_list_parts(block, lang))
    if kind == "code":
        return doc_code_renderable(block, lang)
    if kind == "table":
        # Text cells keep bracketed doc text out of Rich markup. The
        # header carries rows of cells like the web renderer accepts.
        header = list(block.get("header") or [])
        rows = [list(row) for row in block.get("rows") or []]
        if header and isinstance(header[0], list):
            header, extra = header[0], header[1:]
            rows = [[Text(str(cell), style="bold") for cell in row] for row in extra] + rows
        table = Table(header_style="bold blue", caption=block.get("caption", ""))
        for cell in header:
            table.add_column(Text(str(cell)))
        for row in rows:
            table.add_row(*[cell if isinstance(cell, Text) else Text(str(cell)) for cell in row])
        return table
    if kind == "note":
        label = _NOTE_KIND_LABELS.get(block.get("note", ""), "Note")
        runs = [list(run) for run in block.get("runs") or []]
        if runs:
            # The raw parse of an indented note block leaves blank space on
            # the edge runs; the text must sit on the line behind the label.
            runs[0][1] = str(runs[0][1]).lstrip()
            runs[-1][1] = str(runs[-1][1]).rstrip()
        out = Text()
        out.append(label, style="bold")
        out.append(": ")
        out.append_text(doc_runs_text(block.get("text", ""), runs or None))
        return out
    if kind == "deflist":
        out = Text()
        for index, item in enumerate(block.get("items") or []):
            if index:
                out.append("\n")
            out.append(str(item.get("name", "")), style="bold")
            out.append(": ")
            out.append_text(doc_runs_text(item.get("text", ""), item.get("runs")))
        return out
    if kind == "math":
        return Text(block.get("text", "") or block.get("tex", ""))
    return doc_runs_text(block.get("text", ""), block.get("runs"))


def print_doc_sources(doc_sources: list[dict]) -> None:
    """Render the ordered C.1 doc groups, one heading per source entry.

    Groups render in list order and never sort. A linked PTX entry comes
    last because the record appends it last. Headings are Text objects so
    bracketed doc text stays out of Rich markup.
    """
    from rich.text import Text

    for entry in doc_sources:
        lang = "asm" if entry.get("source") == "ptx-isa" else "c"
        console.print(Rule(Text(doc_group_title(entry))))
        for section in entry.get("sections") or []:
            if section.get("heading"):
                console.print(Text(doc_section_title(entry, section), style="bold"))
            for block in section.get("blocks") or []:
                console.print(doc_block_renderable(block, lang))


def print_description_sections(
    description: dict[str, str],
    full: bool = False,
    math_fields: set[str] | frozenset[str] = frozenset(),
) -> None:
    """Render instruction description sections as Rich panels.

    By default, the SDM table sections (Opcode & Modes, Operand Encoding)
    are expanded. Other sections show a collapsed summary line.  Pass
    *full=True* to expand everything. A section in *math_fields* renders
    as TeX math source.
    """
    if not description:
        return
    for key, value in description.items():
        expand = full or key in _EXPANDED_SECTIONS
        _print_section(key, value, expand=expand, math=key in math_fields)


def _print_section(title: str, body: str, expand: bool = True, math: bool = False) -> None:
    from rich.syntax import Syntax
    from rich.text import Text

    if not expand:
        line_count = body.count("\n") + 1
        summary = Text(f"  \u25b8 {title} ({line_count} lines)", style="dim")
        console.print(summary)
        return

    lang = "tex" if math else _section_lang(title)
    if lang:
        syntax = Syntax(body, lang, theme="monokai", word_wrap=True)
        console.print(Panel(syntax, title=Text(title), border_style="dim"))
    else:
        text = console.highlighter(Text(body))
        console.print(Panel(text, title=Text(title), border_style="dim"))


# ---------------------------------------------------------------------------
# High-level render functions
# ---------------------------------------------------------------------------


def render_intrinsic(catalog, item, conn=None, short: bool = False, full: bool = False) -> None:
    """Render full intrinsic detail view to the terminal."""
    table = field_table()
    add_literal_row(table, "signature", item.signature or "-")
    add_literal_row(table, "header", item.header or "-")
    sources = record_doc_sources(item)
    if sources:
        for label, url in doc_source_links(sources):
            add_literal_row(table, label, url)
    elif item.url:
        add_literal_row(table, "source", item.url)
    add_literal_row(table, "architecture", display_architecture(item.architecture))
    add_literal_row(table, "isa", ", ".join(item.isa) or "-")
    add_literal_row(table, "instructions", ", ".join(item.instructions) or "-")
    add_literal_row(table, "category", category_display_text(item))
    if item.description:
        add_literal_row(table, "description", item.description)
    for key in (
        "reference_url",
        "argument_preparation",
        "supported_architectures",
        "classification_path",
        "masking",
        "policy",
        "tail_policy",
        "mask_policy",
    ):
        if item.metadata.get(key):
            add_literal_row(table, key, item.metadata[key])
    add_literal_row(table, "notes", "; ".join(item.notes) or "-")
    linked = linked_instruction_records(catalog, item, conn=conn)
    primary = linked[0] if linked else None
    if primary:
        for key, value in instruction_metadata_rows(primary):
            if key == "summary":
                continue
            add_literal_row(table, key, value)
    console.print(Panel(table, title=Text(f"intrinsic: {item.name}"), border_style="cyan"))
    if not short and sources:
        print_doc_sources(sources)
    elif not short:
        if item.doc_sections:
            print_description_sections(
                item.doc_sections, full=full, math_fields=doc_math_fields(item)
            )
        if primary and primary.description:
            print_description_sections(primary.description, full=full)
    if linked:
        console.print(Rule("intrinsic to instruction mapping", style="cyan"))
        print_mapping("instruction", catalog, item, conn=conn)
        console.print(
            Rule(
                Text(f"instruction details: {display_instruction_title(primary)}"),
                style="magenta",
            )
        )
        if primary.operand_details:
            console.print(operand_panel(primary))
        print_perf_tables(measurement_rows(primary))
        print_latency_pair_tables(primary)


def render_instruction_sections(
    catalog, item, include_title: bool = True, conn=None, short: bool = False, full: bool = False
) -> None:
    """Render instruction detail with optional title panel."""
    sources = record_doc_sources(item)
    if include_title:
        table = field_table()
        add_literal_row(table, "mnemonic", item.mnemonic)
        add_literal_row(table, "form", display_record_form(item))
        add_literal_row(table, "architecture", display_architecture(item.architecture))
        add_literal_row(table, "isa", display_isa(item.isa))
        for key, value in metadata_and_link_rows(item, sources):
            if key != "isa":
                add_literal_row(table, key, value)
        console.print(
            Panel(
                table,
                title=Text(f"instruction: {display_instruction_title(item)}"),
                border_style="magenta",
            )
        )
    else:
        print_instruction_metadata(item)
    if not short and sources:
        print_doc_sources(sources)
    elif not short and item.description:
        print_description_sections(item.description, full=full)
    console.print(Rule("instruction to intrinsic mapping", style="cyan"))
    print_mapping("intrinsic", catalog, item, conn=conn)
    if item.operand_details:
        console.print(operand_panel(item))
    print_perf_tables(measurement_rows(item))
    print_latency_pair_tables(item)


def render_instruction(catalog, item, conn=None, short: bool = False, full: bool = False) -> None:
    """Render full instruction detail view."""
    render_instruction_sections(
        catalog, item, include_title=True, conn=conn, short=short, full=full
    )


def render_search_results(
    results: list[tuple],
) -> None:
    """Render search results table from pre-computed rows.

    Each element in *results* is ``(SearchResult, arch_str, isa_str, lat, cpi)``.
    """
    table = Table(show_header=True, header_style="bold cyan", expand=True)
    table.add_column("#", style="cyan", no_wrap=True)
    # The name wraps and is never cut: the user types it in the next command.
    table.add_column("query", overflow="fold")
    table.add_column("Arch", no_wrap=True)
    table.add_column("ISA", max_width=14, overflow="fold")
    table.add_column("lat", no_wrap=True)
    table.add_column("cpi", no_wrap=True)
    wide = console.size.width >= 100
    if wide:
        table.add_column("summary", overflow="fold")
    for index, (result, arch, isa, lat, cpi) in enumerate(results, start=1):
        summary = [result.subtitle] if wide else []
        add_literal_row(table, index, result.title, arch, isa, lat, cpi, *summary)
    console.print(table)
