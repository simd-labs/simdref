"""Interactive Textual-based terminal UI for simdref.

Provides fuzzy search across intrinsics and instructions with
collapsible detail sections, keyboard navigation, and Rich rendering.

Uses SQLite FTS for fast search instead of loading the full catalog.
"""

from __future__ import annotations

import os
import shutil
import sqlite3
import subprocess
import sys
import time

_PROFILE = os.environ.get("SIMDREF_PROFILE") == "1"


def _profile_log(tag: str, elapsed_ms: float, **extras: object) -> None:
    if not _PROFILE:
        return
    extras_str = " ".join(f"{k}={v}" for k, v in extras.items())
    sys.stderr.write(f"[simdref-profile] {tag} {elapsed_ms:.1f}ms {extras_str}\n")


from rich.console import Group
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text

try:
    from textual import events, on, work
    from textual.app import App, ComposeResult
    from textual.message import Message
    from textual.binding import Binding
    from textual.containers import Horizontal, Vertical, VerticalScroll
    from textual.content import Content
    from textual.screen import ModalScreen
    from textual.widgets import (
        Button,
        Checkbox,
        Collapsible,
        ContentSwitcher,
        Footer,
        Header,
        Input,
        Label,
        ListItem,
        ListView,
        OptionList,
        Select,
        Static,
        TextArea,
    )
except ImportError:  # pragma: no cover - allows non-TUI test environments

    class _TextualStub:
        def __init__(self, *args, **kwargs):
            pass

    class _EventStub:
        pass

    def on(*args, **kwargs):
        def _decorator(fn):
            return fn

        return _decorator

    def work(*args, **kwargs):
        def _decorator(fn):
            return fn

        return _decorator

    class App:  # type: ignore[override]
        pass

    class ModalScreen(_TextualStub):  # type: ignore[override]
        pass

    ComposeResult = object
    Message = _TextualStub
    Binding = _TextualStub
    Content = _TextualStub
    Horizontal = _TextualStub
    Vertical = _TextualStub
    VerticalScroll = _TextualStub
    Button = _TextualStub
    Button.Pressed = _EventStub
    Checkbox = _TextualStub
    Checkbox.Changed = _EventStub
    Collapsible = _TextualStub
    ContentSwitcher = _TextualStub
    Footer = _TextualStub
    Header = _TextualStub
    Input = _TextualStub
    Input.Changed = _EventStub
    Input.Submitted = _EventStub
    Label = _TextualStub
    ListItem = _TextualStub
    ListView = _TextualStub
    ListView.Selected = _EventStub
    ListView.Highlighted = _EventStub
    OptionList = _TextualStub
    OptionList.OptionSelected = _EventStub
    Select = _TextualStub
    Select.Changed = _EventStub
    Static = _TextualStub
    TextArea = _TextualStub
    events = _TextualStub()

from simdref.display import (
    _CODE_SECTION_LANG,
    _EXPANDED_SECTIONS,
    _MEASUREMENT_EXCLUDE_KEYS,
    _MEASUREMENT_PREFERRED_ORDER,
    DEFAULT_ENABLED_ISAS,
    DEFAULT_SUBS,
    FAMILY_SUB_ORDER,
    ISA_FAMILY_ORDER,
    PRESET_ONLY_FAMILIES,
    add_literal_row,
    category_display_text,
    display_architecture,
    display_isa,
    display_instruction_form,
    display_instruction_title,
    display_uarch,
    doc_block_renderable,
    doc_group_title,
    doc_math_fields,
    doc_section_title,
    doc_source_links,
    isa_family,
    operand_flags_text,
    perf_panel_border,
    perf_panel_title,
    provenance_lines,
    record_doc_sources,
    split_perf_rows,
    isa_to_sub_isa,
    instruction_metadata_rows,
    metadata_and_link_rows,
    latency_pair_rows,
    normalize_isa_token,
    measurement_rows,
    uarch_sort_key,
)
from simdref.queries import linked_instruction_records
from simdref.search import SearchResult, _classify_query
from simdref.storage import (
    load_instruction_from_db,
    load_intrinsic_from_db,
    open_db,
    sqlite_schema_is_current,
)

from simdref.models import InstructionRecord, IntrinsicRecord
from simdref.ui_labels import UI_LABELS

# Actions on the Search tab widgets; they are off while that tab is hidden.
_SEARCH_TAB_ACTIONS = frozenset(
    {"back", "toggle_all", "pick", "copy_detail", "list_cursor_down", "list_cursor_up"}
)

_INITIAL_RESULT_BATCH = 50
_RESULT_BATCH_SIZE = 10
_RESULT_PREFETCH_THRESHOLD = 5
# Count cap for the hidden-rows note. The candidate fetch starts at 2*limit
# rows and stops at 5000, so 2500 is the largest count that fetches at all.
_SM_HIDDEN_POOL = 2500


_ISA_FAMILIES: list[str] = [
    name for name, _ in sorted(ISA_FAMILY_ORDER.items(), key=lambda item: item[1])
]

# The chip row mirrors FilterSpec.chip_families: preset-only families stay
# reachable through the preset row, never as a chip.
_ISA_CHIP_FAMILIES: list[str] = [f for f in _ISA_FAMILIES if f not in PRESET_ONLY_FAMILIES]


def _isa_matches_sub(isa: str, sub_isa: str) -> bool:
    """Return whether a raw ISA token belongs to the given sub-ISA."""
    normalized_isa = normalize_isa_token(isa)
    normalized_sub = normalize_isa_token(sub_isa)
    return normalized_isa == normalized_sub or (
        normalized_isa.startswith(normalized_sub) and len(normalized_isa) > len(normalized_sub)
    )


def _normalize_sub_isa_selection(
    enabled_families: set[str],
    enabled_sub_isas: set[str] | None,
    family_subs: dict[str, list[str]],
) -> set[str] | None:
    """Keep only sub-ISAs that belong to enabled families.

    Returns ``None`` when all visible sub-ISAs are effectively enabled.
    """
    visible_subs: set[str] = set()
    for family in enabled_families:
        visible_subs.update(family_subs.get(family, []))
    if not visible_subs:
        return None
    if enabled_sub_isas is None:
        return None
    normalized = {sub for sub in enabled_sub_isas if sub in visible_subs}
    if not normalized or normalized == visible_subs:
        return None
    return normalized


def _lru_order(order: list, key: object) -> None:
    """Move *key* to the end of *order* (no-op when absent)."""
    try:
        order.remove(key)
    except ValueError:
        pass
    order.append(key)


def _lru_evict(cache: dict, order: list, cap: int) -> None:
    """Drop least-recently-used keys past *cap* from *cache* and *order*."""
    while len(order) > cap:
        evict = order.pop(0)
        cache.pop(evict, None)


# Native clipboard commands per direction: (wayland, x11, macos).
# The Wayland or X11 tools are tried first, in table order; the macOS tool
# always runs last.
_CLIPBOARD_TOOLS = {
    "write": (
        ["wl-copy"],
        [["xclip", "-selection", "clipboard"], ["xsel", "--clipboard", "--input"]],
        ["pbcopy"],
    ),
    "read": (
        ["wl-paste"],
        [["xclip", "-selection", "clipboard", "-o"], ["xsel", "--clipboard", "--output"]],
        ["pbpaste"],
    ),
}


def _clipboard_commands(direction: str) -> list[list[str]]:
    """Ordered native clipboard commands for *direction* ('write' or 'read')."""
    wayland, x11, macos = _CLIPBOARD_TOOLS[direction]
    primary = [wayland] if os.environ.get("WAYLAND_DISPLAY") else x11
    return [*primary, macos]


# ---------------------------------------------------------------------------
# FTS search
# ---------------------------------------------------------------------------


def _name_match_score(name: str, terms: list[str]) -> int:
    """Score how well query terms match a name. Higher = better match.

    Rewards: all terms present in name, contiguous terms, exact substrings.
    """
    name_lower = name.lower().replace("_", " ")
    score = 0
    # Count how many terms appear in the name
    matched = sum(1 for t in terms if t in name_lower)
    score += matched * 10
    # Bonus if ALL terms are in the name
    if matched == len(terms):
        score += 50
    # Bonus for contiguous substring: "256 add ps" in "mm256 add ps"
    query_joined = " ".join(terms)
    if query_joined in name_lower:
        score += 100
    # Bonus for underscore-joined match: "256_add_ps" in name
    query_underscored = "_".join(terms)
    if query_underscored in name.lower():
        score += 100
    # Penalty for longer names (prefer more specific matches)
    score -= len(name) // 10
    return score


def _fts_search(
    conn: sqlite3.Connection,
    query: str,
    enabled_families: set[str],
    enabled_sub_isas: set[str] | None = None,
    offset: int = 0,
    limit: int = 30,
    enabled_kinds: set[str] | None = None,
    min_sm: str = "",
    sm_floors: dict[str, str] | None = None,
    enabled_arm_arch: set[str] | frozenset[str] | None = None,
    arm_archs: dict[str, str] | None = None,
    enabled_category: str = "",
) -> list[SearchResult]:
    """Search using SQLite FTS5 with ISA family and sub-ISA filtering."""
    _t_start = time.perf_counter() if _PROFILE else 0.0
    results: list[SearchResult] = []
    fts_query = query.replace('"', '""').replace("*", "")
    if not fts_query.strip():
        return results
    terms = [t.lower() for t in fts_query.replace("_", " ").strip().split() if t]
    if not terms:
        return results
    term_expr = " ".join(f'"{t}"*' for t in terms)
    # Search name/name_tokens first (precise), fall back to all columns (broad)
    fts_expr = f"{{name name_tokens}} : {term_expr}"
    fts_expr_broad = term_expr

    # Build an ISA LIKE-clause fragment so SQLite can drop non-matching rows
    # before we ever hand them to Python. Sub-ISA tokens (e.g. "SSE2") are
    # substring-matched against the isa column.
    #
    # Families without a sub-ISA breakdown (e.g. "x86", "MMX", "APX", "AVX10",
    # "SVML", "Other") have raw ISA tokens like "I86" or "BMI1" — none of which
    # contain the family-name string. We can't construct a sound LIKE pattern
    # for those, so when any such family is enabled we skip the SQL pushdown
    # entirely and let the Python `_isa_visible` post-filter do the work.
    # Bias scoring by query classification (mirrors the web SPA): a mnemonic
    # query like "add" should rank instructions above intrinsics, while an
    # `_mm…`/`__m…` query should still favour intrinsics. Neutral queries get
    # no kind bias.
    qkind = _classify_query(query)
    if qkind == "instruction":
        intrinsic_bias, instruction_bias, default_kind = -10, 35, "instruction"
    elif qkind == "intrinsic":
        intrinsic_bias, instruction_bias, default_kind = 35, -10, "intrinsic"
    else:
        intrinsic_bias, instruction_bias, default_kind = 0, 0, "intrinsic"

    has_no_sub_family = bool(enabled_families) and any(
        not FAMILY_SUB_ORDER.get(fam) for fam in enabled_families
    )
    isa_like_tokens: list[str] = []
    if not has_no_sub_family and enabled_sub_isas is not None:
        isa_like_tokens.extend(enabled_sub_isas)
    # Normalise the isa column the same way _isa_matches_sub does: strip
    # hyphens so "AVX-512F" matches a pushed-down "AVX512F" pattern. REPLACE
    # isn't indexed, but it runs only over FTS-matching rows.
    if isa_like_tokens:
        normalized_tokens = [tok.replace("-", "") for tok in isa_like_tokens]
        isa_like_sql = (
            "(" + " OR ".join("REPLACE(isa, '-', '') LIKE ?" for _ in normalized_tokens) + ")"
        )
        isa_like_params = [f"%{tok}%" for tok in normalized_tokens]
    else:
        isa_like_sql = ""
        isa_like_params = []

    def _isa_visible(isa_str: str) -> bool:
        parts = [v.strip() for v in isa_str.replace(",", " ").split() if v.strip()]
        families = {isa_family(v) for v in parts}
        if enabled_families and not families & enabled_families:
            return False
        if enabled_sub_isas is not None:
            for p in parts:
                for sub in enabled_sub_isas:
                    if _isa_matches_sub(p, sub):
                        return True
                if isa_family(p) not in FAMILY_SUB_ORDER:
                    return True
            return False
        return True

    # Collect candidates and re-rank by name match quality
    candidates: list[tuple[int, SearchResult]] = []

    seen: set[str] = set()

    def _arm_row_visible(isa_str: str, key: str) -> bool:
        """The arm_arch facet on one row, keyed like the web export."""
        if not enabled_arm_arch:
            return True
        from simdref.filters import arm_arch_visible

        tokens = [v.strip() for v in isa_str.replace(",", " ").split() if v.strip()]
        return arm_arch_visible(tokens, (arm_archs or {}).get(key), enabled_arm_arch)

    def _target_candidate_count() -> int:
        return offset + limit + max(limit, 20)

    # With the ISA LIKE filter in SQL, fetch_limit can stay modest — the
    # filter drops non-matching rows before they reach Python.
    isa_filter_clause = f" AND {isa_like_sql}" if isa_like_sql else ""

    def _query_rows(expr: str, sqls: tuple[str, ...], key: str) -> list[sqlite3.Row]:
        """Fetch rows via *sqls* (first success wins), doubling the fetch
        limit until enough ISA-visible rows are found or the cap is hit."""
        rows: list[sqlite3.Row] = []
        fetch_limit = max((offset + limit) * 2, 60)
        while fetch_limit <= 5000:
            for sql in sqls:
                try:
                    rows = conn.execute(sql, (expr, *isa_like_params, fetch_limit)).fetchall()
                    break
                except sqlite3.OperationalError:
                    continue
            visible = sum(
                1 for row in rows if row[key] not in seen and _isa_visible(row["isa"] or "")
            )
            if visible >= _target_candidate_count() or len(rows) < fetch_limit:
                return rows
            fetch_limit *= 2
        return rows

    intrinsic_sqls = (
        f"SELECT name, summary, description, isa, category FROM intrinsics_fts WHERE intrinsics_fts MATCH ?{isa_filter_clause} ORDER BY rank LIMIT ?",
        f"SELECT name, description, isa, category FROM intrinsics_fts WHERE intrinsics_fts MATCH ?{isa_filter_clause} ORDER BY rank LIMIT ?",
    )
    instruction_sql = f"""
        SELECT instructions_data.db_key, instructions_fts.key, instructions_fts.summary, instructions_fts.isa
        FROM instructions_fts
        JOIN instructions_data ON instructions_data.rowid = instructions_fts.rowid
        WHERE instructions_fts MATCH ?{isa_filter_clause.replace("REPLACE(isa,", "REPLACE(instructions_fts.isa,")}
        ORDER BY rank
        LIMIT ?
        """

    # Search name columns first (precise), then broaden to all columns.
    # The name-only query uses {name name_tokens} column filter which
    # requires schema v7+; fall back to broad search on OperationalError.
    search_exprs = [fts_expr, fts_expr_broad]
    want_intrinsic = enabled_kinds is None or "intrinsic" in enabled_kinds
    want_instruction = enabled_kinds is None or "instruction" in enabled_kinds
    for expr in search_exprs:
        rows = _query_rows(expr, intrinsic_sqls, "name") if want_intrinsic else []
        for row in rows:
            if row["name"] in seen or not _isa_visible(row["isa"] or ""):
                continue
            if not _arm_row_visible(row["isa"] or "", row["name"]):
                continue
            # The category facet narrows category-carrying rows only: rows
            # without a category stay visible, like on the web.
            if enabled_category and row["category"] and row["category"] != enabled_category:
                continue
            seen.add(row["name"])
            subtitle = (
                (row["summary"] if "summary" in row.keys() else "") or row["description"] or ""
            )
            result = SearchResult(
                kind="intrinsic",
                key=row["name"],
                title=row["name"],
                subtitle=subtitle,
                score=100,
            )
            candidates.append((_name_match_score(row["name"], terms) + intrinsic_bias, result))

        irows = _query_rows(expr, (instruction_sql,), "db_key") if want_instruction else []
        for row in irows:
            if row["db_key"] in seen or not _isa_visible(row["isa"] or ""):
                continue
            if not _arm_row_visible(row["isa"] or "", row["db_key"]):
                continue
            seen.add(row["db_key"])
            result = SearchResult(
                kind="instruction",
                key=row["db_key"],
                title=display_instruction_form(row["key"]),
                subtitle=row["summary"] or "",
                score=90,
            )
            candidates.append((_name_match_score(row["key"], terms) + instruction_bias, result))

    # Sort by (biased) match score descending. The kind tiebreaker follows the
    # query classification so a mnemonic-like query ("add") doesn't get its
    # instructions buried under intrinsics with identical text scores.
    if min_sm:
        from simdref.filters import runs_on_sm

        floors = sm_floors or {}
        candidates = [c for c in candidates if runs_on_sm(floors.get(c[1].key, ""), min_sm)]
    candidates.sort(
        key=lambda c: (
            -c[0],
            0 if c[1].kind == default_kind else 1,
        )
    )
    results = [r for _, r in candidates[offset : offset + limit]]
    if _PROFILE:
        _profile_log(
            "_fts_search", (time.perf_counter() - _t_start) * 1000, q=repr(query), n=len(results)
        )
    return results


# Result rows fit 100 columns: badges first, the summary takes the rest.
_ROW_SUBTITLE_MAX = 92

# The web start page examples, in its wording.
_EMPTY_QUERY_EXAMPLES = ("_mm_add_ps", "vaddq_f32", "gather")


def _annotate_uarch_pairs() -> list[tuple[str, str]]:
    """Microarch choices for the annotate Arch select, like the web.

    The web lists the uarch keys its measurement rows carry; every such
    key is a canonical core id, so the select offers that registry.
    """
    from simdref.perf_sources.cores import CANONICAL_CORES

    return [(uid, uid) for uid in sorted({core.canonical_id for core in CANONICAL_CORES})]


def _row_subtitle(summary: str, badges: str, perf: str) -> str:
    """Build one result row subtitle: badges, perf, then the summary.

    The summary takes the leftover width, so the badges never clip at
    100 columns.
    """
    prefix = " | ".join(part for part in (badges, perf) if part)
    if not prefix:
        return summary[:_ROW_SUBTITLE_MAX]
    budget = max(16, _ROW_SUBTITLE_MAX - len(prefix) - 3)
    return f"{prefix} | {summary[:budget]}"


def _attach_row_badges(conn: sqlite3.Connection, results: list[SearchResult]) -> None:
    """Add the web result row badges: arch, ISA and best lat/cpi.

    Values match the web search entries: ``display_architecture`` and
    ``display_isa`` badges, and ``variant_perf_summary`` perf values. An
    intrinsic row takes them from its primary linked instruction, like
    the web export.
    """
    from simdref.perf import record_iclass, variant_perf_summary
    from simdref.storage import load_intrinsic_from_db, load_instruction_from_db

    cache: dict[str, object] = {}
    for result in results:
        if result.kind == "intrinsic":
            item = load_intrinsic_from_db(conn, result.key)
            if item is None:
                continue
            lat, cpi = "-", "-"
            for ref in item.instruction_refs:
                key = ref.get("key", "") if isinstance(ref, dict) else ""
                if not key:
                    continue
                record = cache.get(key)
                if record is None:
                    record = load_instruction_from_db(conn, key)
                    cache[key] = record
                if record is not None:
                    lat, cpi = variant_perf_summary(record.arch_details, record_iclass(record))
                    break
        else:
            item = load_instruction_from_db(conn, result.key)
            if item is None:
                continue
            lat, cpi = variant_perf_summary(item.arch_details, record_iclass(item))
        arch = display_architecture(item.architecture)
        isa = display_isa(item.isa)
        # The web renders the ISA badge only when it differs from the arch.
        badges = arch if isa in {"", "-"} or isa == arch else f"{arch} {isa}"
        perf = " ".join(
            part
            for part in (
                f"LAT {lat}" if lat not in {"-", ""} else "",
                f"CPI {cpi}" if cpi not in {"-", ""} else "",
            )
            if part
        )
        result.subtitle = _row_subtitle(result.subtitle, badges, perf)


# ---------------------------------------------------------------------------
# Widgets
# ---------------------------------------------------------------------------


class _AnnSplitter(Static):
    """Draggable vertical splitter between the annotate input and output.

    Mouse drag adjusts the split ratio; arrow keys also work when focused.
    Emits a custom message so the App can re-flow the panes."""

    DEFAULT_CSS = ""  # styled from the App's global CSS block

    can_focus = True

    class Moved(Message):
        def __init__(self, ratio: float) -> None:
            super().__init__()
            self.ratio = max(0.1, min(0.9, ratio))

    def __init__(self, *, glyph: str = "║", id: str | None = None) -> None:
        super().__init__(glyph, id=id, classes="ann-splitter")
        self._dragging = False

    def on_mouse_down(self, event: events.MouseDown) -> None:  # pragma: no cover - UI wiring
        self._dragging = True
        self.add_class("-dragging")
        self.capture_mouse(True)
        event.stop()

    def on_mouse_up(self, event: events.MouseUp) -> None:  # pragma: no cover - UI wiring
        if not self._dragging:
            return
        self._dragging = False
        self.remove_class("-dragging")
        self.capture_mouse(False)
        event.stop()

    def on_mouse_move(self, event: events.MouseMove) -> None:  # pragma: no cover - UI wiring
        if not self._dragging:
            return
        parent = self.parent
        if parent is None:
            return
        parent_region = parent.region
        if parent_region.width <= 0:
            return
        # event.screen_x is relative to the screen origin; shift into parent coords.
        x_in_parent = event.screen_x - parent_region.x
        ratio = x_in_parent / parent_region.width
        self.post_message(self.Moved(ratio))

    def on_key(self, event: events.Key) -> None:  # pragma: no cover - UI wiring
        if event.key in ("left", "right"):
            delta = -0.05 if event.key == "left" else 0.05
            # Nudge from the App's stored ratio; the App clamps the result.
            self.post_message(self.Moved(self.app._ann_split_ratio + delta))
            event.stop()


class _ToggleChip(Static):
    """Base clickable toggle chip for ISA/category filters."""

    DEFAULT_CSS = """
    _ToggleChip {
        width: auto;
        height: 1;
        padding: 0 1;
        margin: 0 0 0 1;
    }
    _ToggleChip.enabled {
        background: $accent;
        color: $text;
    }
    _ToggleChip.disabled {
        background: $surface;
        color: $text-muted;
    }
    """

    class Toggled(Message):
        """Posted when a toggle chip is clicked."""

        def __init__(self, toggle: _ToggleChip) -> None:
            super().__init__()
            self.toggle = toggle

    def __init__(self, label: str, enabled: bool = False) -> None:
        super().__init__(label, markup=False)
        self.label_text = label
        self.enabled = enabled
        self.add_class("enabled" if enabled else "disabled")

    def on_click(self) -> None:
        self.enabled = not self.enabled
        self.remove_class("enabled" if not self.enabled else "disabled")
        self.add_class("enabled" if self.enabled else "disabled")
        self.post_message(self.Toggled(self))

    def set_enabled(self, enabled: bool) -> None:
        """Update the enabled state without firing a Toggled event."""
        if self.enabled == enabled:
            return
        self.enabled = enabled
        self.remove_class("enabled" if not enabled else "disabled")
        self.add_class("enabled" if enabled else "disabled")


class ToggleAllLabel(Static):
    """Clickable label that toggles all sibling chips on/off."""

    class Clicked(Message):
        def __init__(self, label: ToggleAllLabel) -> None:
            super().__init__()
            self.label = label

    def on_click(self) -> None:
        self.post_message(self.Clicked(self))


class PresetButton(Static):
    """Clickable button that applies a named preset."""

    class Clicked(Message):
        def __init__(self, mode: str) -> None:
            super().__init__()
            self.mode = mode

    def __init__(self, label: str, mode: str, **kwargs) -> None:
        super().__init__(label, **kwargs)
        self.mode = mode

    def set_active(self, active: bool) -> None:
        self.set_class(active, "active")

    def on_click(self) -> None:
        self.post_message(self.Clicked(self.mode))


class IsaToggle(_ToggleChip):
    """A clickable ISA family toggle chip."""

    def __init__(self, family: str, enabled: bool = False) -> None:
        super().__init__(family, enabled)
        self.family = family


class SubIsaToggle(_ToggleChip):
    """A clickable sub-ISA extension toggle chip."""

    def __init__(self, isa: str, enabled: bool = True) -> None:
        super().__init__(isa, enabled)
        self.isa = isa


class KindToggle(_ToggleChip):
    """Toggle chip for result kind (intrinsic | instruction)."""

    def __init__(self, kind: str, label: str, enabled: bool = True) -> None:
        super().__init__(label, enabled)
        self.kind = kind


class PerfKindToggle(_ToggleChip):
    """Toggle chip for a perf source kind (measured | modeled)."""

    def __init__(self, kind: str, label: str, enabled: bool = True) -> None:
        super().__init__(label, enabled)
        self.kind = kind


class RelatedList(OptionList):
    """Selectable list of related entries: Enter opens the entry.

    Each entry is ``(kind, key, label)``: the label is one line with the
    entry key and its summary, like the web related tables.
    """

    DEFAULT_CSS = """
    RelatedList {
        height: auto;
        max-height: 24;
        padding: 0;
    }
    """

    class Opened(Message):
        """Posted when the user opens a related entry."""

        def __init__(self, entry_kind: str, entry_key: str) -> None:
            super().__init__()
            self.entry_kind = entry_kind
            self.entry_key = entry_key

    def __init__(self, entries: list[tuple[str, str, str]]) -> None:
        super().__init__(*[Content(label) for _kind, _key, label in entries])
        self.entries = entries

    @on(OptionList.OptionSelected)
    def open_entry(self, event) -> None:
        """Post the picked entry for the app to open."""
        kind, key, _label = self.entries[event.option_index]
        self.post_message(self.Opened(kind, key))


class SmChip(Static):
    """Chip that cycles the sm level filter: off, then each catalog floor."""

    DEFAULT_CSS = """
    SmChip {
        width: auto;
        height: 1;
        padding: 0 1;
        margin: 0 0 0 1;
        background: $surface;
        color: $warning;
    }
    SmChip.active {
        background: $accent;
        color: $text;
    }
    """

    class Changed(Message):
        """Posted when the picked sm level changes."""

        def __init__(self, min_sm: str) -> None:
            super().__init__()
            self.min_sm = min_sm

    def __init__(self, levels: list[str], **kwargs) -> None:
        super().__init__("SM: off", **kwargs)
        self.levels = list(levels)
        self.min_sm = ""

    def _label(self) -> str:
        return f"SM: {self.min_sm or 'off'}"

    def on_click(self) -> None:
        """Cycle off -> each catalog floor -> off."""
        index = self.levels.index(self.min_sm) + 1 if self.min_sm in self.levels else 0
        self.min_sm = self.levels[index] if index < len(self.levels) else ""
        self.update(self._label())
        self.set_class(bool(self.min_sm), "active")
        self.post_message(self.Changed(self.min_sm))


class SearchInput(Input):
    """Search box with result-navigation arrow key behavior."""

    def key_down(self) -> None:
        app = self.app
        if hasattr(app, "_move_result_focus"):
            app._move_result_focus(1)

    def key_up(self) -> None:
        app = self.app
        if hasattr(app, "_move_result_focus"):
            app._move_result_focus(-1)

    async def _on_key(self, event: events.Key) -> None:  # type: ignore[override]
        # '?' always opens the help modal; if we let the Input consume it we
        # would instead insert a literal '?' into the search value.
        if event.character == "?":
            event.prevent_default()
            event.stop()
            action = getattr(self.app, "action_show_help", None)
            if action is not None:
                action()
            return
        await super()._on_key(event)


class ResultItem(ListItem):
    """A search result list item carrying the underlying SearchResult.

    Row format (single line, plus a dim summary on a second line): the
    mnemonic/name on the left, then a right-aligned dim ``kind`` chip.
    """

    def __init__(self, result: SearchResult, index: int) -> None:
        self.result = result
        title_color = "cyan" if result.kind == "intrinsic" else "magenta"
        subtitle = (result.subtitle or "").split("\n")[0]
        head = [(f"{index:>2}", "dim"), " ", (result.title, f"{title_color} bold")]
        if subtitle:
            head += ["  ", (subtitle, "dim italic")]
        head += ["    ", (result.kind, "dim")]
        super().__init__(Static(Content.assemble(*head)))


class ExampleItem(ListItem):
    """Empty-query example row: Enter runs the example query."""

    def __init__(self, example: str) -> None:
        self.example = example
        super().__init__(Static(f"  [green]Try:[/] [bold]{example}[/]", markup=True))


class _AnnInput(TextArea):
    """Annotate input TextArea using Textual's native editing actions."""

    def action_paste(self) -> None:
        app = self.app
        text = None
        prepare = getattr(app, "_prepare_annotate_clipboard_for_paste", None)
        if prepare is not None:
            text = prepare()
            if text is None:
                return
        else:
            text = getattr(app, "clipboard", "") or ""
            if not text:
                return
        super().action_paste()
        try:
            app.query_one("#ann-status", Label).update(f"Pasted {len(text)} chars")
        except Exception:
            pass
        schedule = getattr(app, "_schedule_annotate", None)
        if schedule is not None:
            schedule(delay=0.75 if len(text) > 5000 else 0.35)


class _AnnOutput(Static):
    """Annotate output pane — focusable, copies its full rendered text."""

    can_focus = True

    BINDINGS = [
        Binding("ctrl+c", "copy_all", "Copy all", show=False),
    ]

    def action_copy_all(self) -> None:
        app = self.app
        fn = getattr(app, "_ann_copy_output", None)
        if fn is not None:
            fn()


class AnnContextMenu(ModalScreen):
    """Right-click context menu for the annotate input/output panes."""

    BINDINGS = [
        Binding("escape", "dismiss", "Close", show=False),
        Binding("q", "dismiss", "Close", show=False),
    ]

    DEFAULT_CSS = """
    AnnContextMenu {
        align: center middle;
        background: rgba(0, 0, 0, 0.35);
    }
    AnnContextMenu > Vertical {
        width: 28;
        height: auto;
        border: thick $primary;
        background: $surface;
        padding: 0;
    }
    AnnContextMenu Button {
        width: 100%;
        border: none;
        background: $surface;
        color: $text;
        content-align: left middle;
        padding: 0 2;
        height: 1;
    }
    AnnContextMenu Button:hover,
    AnnContextMenu Button:focus {
        background: $accent 25%;
        color: $accent;
        text-style: bold;
    }
    """

    def __init__(self, target_id: str, has_selection: bool) -> None:
        super().__init__()
        self._target_id = target_id
        self._has_selection = has_selection

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Button("Cut", id="ctx-cut", disabled=not self._has_selection)
            yield Button(
                "Copy",
                id="ctx-copy",
                disabled=not self._has_selection and self._target_id == "ann-input",
            )
            yield Button("Paste", id="ctx-paste")
            yield Button("Select All", id="ctx-select-all")
            yield Button("Clear", id="ctx-clear")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = getattr(event.button, "id", "") or ""
        app = self.app
        fn = getattr(app, "_ctx_action", None)
        # Dispatch via a helper on the app so the action runs in the
        # right context after the modal pops.
        self.dismiss()
        if fn is not None:
            fn(bid, self._target_id)

    def action_dismiss(self) -> None:  # type: ignore[override]
        self.app.pop_screen()


class HelpScreen(ModalScreen):
    """Modal overlay listing active keybindings."""

    BINDINGS = [
        Binding("escape", "dismiss", "Close", show=True),
        Binding("q", "dismiss", "Close", show=False),
        Binding("?", "dismiss", "Close", show=False),
    ]

    DEFAULT_CSS = """
    HelpScreen {
        align: center middle;
    }
    HelpScreen > Static {
        width: 64;
        max-height: 24;
        border: thick $primary;
        background: $surface;
        padding: 1 2;
    }
    """

    def __init__(self, bindings) -> None:
        super().__init__()
        self._bindings_source = bindings

    def compose(self) -> ComposeResult:
        rows: list[str] = ["[b]simdref — keybindings[/b]", ""]
        seen: set[tuple[str, str]] = set()
        for binding in self._bindings_source:
            key = getattr(binding, "key_display", None) or getattr(binding, "key", "")
            action = getattr(binding, "action", "")
            description = getattr(binding, "description", "") or action
            # The "1-9" row stands for the nine digit bindings.
            if not key or key.isdigit() or (key, action) in seen:
                continue
            seen.add((key, action))
            rows.append(f"[cyan]{key:<10}[/] {description}")
        rows.append("")
        rows.append("[dim]esc / q / ? to close[/]")
        yield Static("\n".join(rows), markup=True)

    def action_dismiss(self) -> None:  # type: ignore[override]
        self.app.pop_screen()


class SimdrefApp(App):
    """Interactive SIMD reference browser."""

    TITLE = "simdref"

    CSS = """
    #tabs-bar {
        dock: top;
        height: 1;
        margin: 0 1;
    }
    #tabs-bar .tab-btn {
        width: auto;
        color: $text-muted;
        padding: 0 2;
        margin: 0 1 0 0;
        text-style: none;
        background: transparent;
        border: none;
    }
    #tabs-bar .tab-btn:hover { color: $text; }
    #tabs-bar .tab-btn.active {
        color: $accent;
        text-style: bold underline;
    }
    #view-switcher { height: 1fr; }
    #annotate-view { height: 1fr; layout: vertical; }
    #ann-toolbar {
        height: auto;
        padding: 0 1;
    }
    #ann-toolbar Checkbox { margin: 0 2 0 0; width: auto; border: none; padding: 0; background: transparent; }
    #ann-toolbar Select { width: 22; margin: 0 1 0 0; }
    #ann-toolbar Label { width: auto; margin: 0 1 0 0; color: $text-muted; }
    #ann-panes {
        height: 1fr;
        margin: 0 1;
    }
    #ann-input, #ann-output-wrap {
        border: solid $primary;
        height: 100%;
    }
    #ann-input { width: 33fr; }
    #ann-output-wrap { width: 67fr; }
    #ann-output {
        height: auto;
        min-height: 100%;
        padding: 0 1;
    }
    .ann-splitter {
        width: 1;
        height: 100%;
        background: $primary 20%;
        color: $accent;
        content-align: center middle;
    }
    .ann-splitter:hover, .ann-splitter.-dragging {
        background: $accent 50%;
    }
    #ann-status {
        dock: bottom;
        height: 1;
        margin: 0 1;
        color: $text-muted;
    }
    #search-input {
        dock: top;
        margin: 0 1;
    }
    #isa-bar {
        height: 1;
        margin: 0 1;
        overflow-x: auto;
    }
    /* Family chips drop inner padding so the bar fits a 100-column
       terminal without a scrollbar covering the row. */
    #isa-bar _ToggleChip {
        padding: 0;
    }
    #preset-bar {
        height: 1;
        margin: 0 1;
        overflow-x: auto;
    }
    #kind-bar {
        height: 1;
        margin: 0 1;
        overflow-x: auto;
    }
    #kind-bar .isa-label {
        width: auto;
        color: $text-muted;
        padding: 0 1 0 0;
        text-style: underline;
    }
    #kind-bar Select {
        width: 22;
        margin: 0 1 0 0;
    }
    #sub-isa-container {
        height: auto;
        max-height: 10;
        margin: 0 1;
        overflow-y: auto;
    }
    .sub-isa-row {
        height: 1;
    }
    .sub-isa-row .sub-fam-label {
        width: 10;
        color: $text-muted;
        text-style: underline;
    }
    #isa-bar .isa-label {
        width: auto;
        color: $text-muted;
        padding: 0 1 0 0;
        text-style: underline;
    }
    .preset-btn {
        width: auto;
        background: $surface;
        color: $warning;
        padding: 0 1;
        margin: 0 0 0 1;
        text-style: bold;
    }
    .preset-btn.active {
        background: $accent;
        color: $text;
    }
    /* Results list sizes to its content but never takes more than 20% of
       the terminal height. Detail pane soaks up the remainder with 1fr,
       so short result lists (e.g. 2 matches) don't leave blank rows above
       a cramped detail view. */
    #results-list {
        height: auto;
        max-height: 20%;
        border: solid $accent;
        margin: 0 1;
        overflow-y: scroll;
    }
    #detail-scroll {
        height: 1fr;
        margin: 0 1;
        border: solid $primary;
    }
    #status-label {
        dock: bottom;
        height: 1;
        margin: 0 1;
        color: $text-muted;
    }
    """

    BINDINGS = [
        Binding("/", "focus_search", "Search", show=True),
        Binding("ctrl+k", "focus_search", "Search", show=False),
        Binding("?", "show_help", "Help", show=True, priority=True),
        Binding("escape", "back", "Back", show=True),
        Binding("f", "toggle_all", "Expand/Collapse All", show=True),
        Binding("1-9", "pick(0)", "Pick result", show=True, key_display="1-9"),
        Binding("c", "copy_detail", "Copy", show=True),
        Binding("ctrl+t", "switch_tab", "Switch tab", show=True, priority=True, key_display="^t"),
        Binding(
            "ctrl+left",
            "ann_split(-0.05)",
            "Narrow input pane",
            show=False,
            priority=True,
            key_display="^←",
        ),
        Binding(
            "ctrl+right",
            "ann_split(0.05)",
            "Widen input pane",
            show=False,
            priority=True,
            key_display="^→",
        ),
        Binding("q", "quit", "Quit", show=True),
        Binding("ctrl+d", "quit", "Quit", show=True, priority=True, key_display="^d"),
        # Non-priority so TextArea / Input consume letters while focused —
        # otherwise pasted asm containing "j"/"k" gets swallowed.
        Binding("j", "list_cursor_down", "Next result", show=False),
        Binding("k", "list_cursor_up", "Previous result", show=False),
        *[Binding(str(n), f"pick({n})", show=False) for n in range(1, 10)],
    ]

    def __init__(
        self,
        initial_query: str = "",
        initial_preset: str | None = None,
        *,
        initial_view: str = "search",
        initial_asm: str = "",
    ) -> None:
        super().__init__()
        self._initial_query = initial_query
        self._initial_preset = initial_preset
        self._initial_view = initial_view if initial_view in ("search", "annotate") else "search"
        self._initial_asm = initial_asm
        self._annotate_debounce_timer = None  # textual Timer, set in on_mount
        self._ann_split_ratio: float = 0.33  # fraction of width for input pane
        self._current_results: list[SearchResult] = []
        self._current_query: str = ""
        self._has_more_results = False
        self._all_expanded = False
        self._conn: sqlite3.Connection | None = None
        self._enabled_families: set[str] = set(DEFAULT_ENABLED_ISAS)
        # Build initial sub-ISA set from defaults for enabled families
        initial_subs: set[str] = set()
        for fam in DEFAULT_ENABLED_ISAS:
            initial_subs.update(DEFAULT_SUBS.get(fam, set()))
        self._enabled_sub_isas: set[str] | None = initial_subs if initial_subs else None
        self._current_detail: IntrinsicRecord | InstructionRecord | None = None
        self._current_detail_token: int = 0
        # LRU caches keyed by (kind, key) so arrow-key navigation through
        # results hits cache instead of re-loading + re-building.
        self._detail_cache: dict[tuple[str, str], IntrinsicRecord | InstructionRecord] = {}
        self._detail_cache_order: list[tuple[str, str]] = []
        self._render_cache: dict[tuple[str, str], list[tuple]] = {}
        self._render_cache_order: list[tuple[str, str]] = []
        self._detail_cache_cap = 256
        # Map family -> list of sub-ISA names present in the DB
        self._family_subs: dict[str, list[str]] = {}
        self._enabled_kinds: set[str] = {"intrinsic", "instruction"}
        self._ann_local_clipboard_valid = False
        # Cached frozensets of filter state passed to _fts_search; cleared
        # whenever a toggle changes. Avoids rebuilding sets per keystroke.
        self._filter_fs_cache: tuple[frozenset[str], frozenset[str] | None] | None = None
        # sm filter: the chosen level and the record-key -> floor map.
        self._min_sm: str = ""
        self._sm_floors: dict[str, str] | None = None
        # arm_arch facet from the active preset, and the name -> bucket map.
        self._arm_arch: frozenset[str] | None = None
        self._arm_archs: dict[str, str] | None = None
        # Category facet: one category name, or "" for no filter.
        self._active_category: str = ""
        # Perf source kinds shown in the detail panes (measured | modeled).
        self._enabled_perf_kinds: set[str] = {"measured", "modeled"}
        # The preset the filter state still matches exactly, or None after a
        # hand toggle. Drives the preset button style and the ISA summary.
        self._active_preset: str | None = None

    def compose(self) -> ComposeResult:
        yield Header(show_clock=False)
        with Horizontal(id="tabs-bar"):
            yield Static("Search", id="tab-search", classes="tab-btn")
            yield Static("Annotate", id="tab-annotate", classes="tab-btn")
        with ContentSwitcher(id="view-switcher", initial=f"view-{self._initial_view}"):
            with Vertical(id="view-search"):
                yield SearchInput(
                    placeholder="Search intrinsics and instructions...",
                    id="search-input",
                    value=self._initial_query,
                )
                with Horizontal(id="isa-bar"):
                    yield ToggleAllLabel("ISA:", classes="isa-label", id="isa-toggle-all")
                    for family in _ISA_CHIP_FAMILIES:
                        yield IsaToggle(family, enabled=family in self._enabled_families)
                    yield SmChip([], id="sm-chip")
                with Horizontal(id="preset-bar"):
                    yield PresetButton("Default", "default", classes="preset-btn")
                    yield PresetButton("Intel", "intel", classes="preset-btn")
                    yield PresetButton("Arm32", "arm32", classes="preset-btn")
                    yield PresetButton("Arm64", "arm64", classes="preset-btn")
                    yield PresetButton("RISC-V", "riscv", classes="preset-btn")
                    yield PresetButton("CUDA", "cuda", classes="preset-btn")
                    yield PresetButton("None", "none", classes="preset-btn")
                    yield PresetButton("All", "all", classes="preset-btn")
                yield VerticalScroll(id="sub-isa-container")
                with Horizontal(id="kind-bar"):
                    yield ToggleAllLabel("Kind:", classes="isa-label", id="kind-label")
                    yield KindToggle(
                        "intrinsic",
                        UI_LABELS["kind_intrinsic"].lower(),
                        enabled="intrinsic" in self._enabled_kinds,
                    )
                    yield KindToggle(
                        "instruction",
                        UI_LABELS["kind_instruction"].lower(),
                        enabled="instruction" in self._enabled_kinds,
                    )
                    yield Static("Perf:", classes="isa-label", id="perf-kind-label")
                    yield PerfKindToggle("measured", "measured", enabled=True)
                    yield PerfKindToggle("modeled", "modeled", enabled=True)
                    yield Static("Category:", classes="isa-label", id="cat-label")
                    yield Select(
                        [("all", "")],
                        value="",
                        allow_blank=False,
                        id="cat-select",
                        tooltip=(
                            "Narrow intrinsics to one category. "
                            "Entries without a category stay visible."
                        ),
                    )
                yield ListView(id="results-list")
                yield VerticalScroll(id="detail-scroll")
            with Vertical(id="view-annotate"):
                with Horizontal(id="ann-toolbar"):
                    yield Label("ISA")
                    yield Select(
                        [("x86", "x86"), ("arm", "arm"), ("riscv", "riscv"), ("any", "")],
                        value="x86",
                        allow_blank=False,
                        id="ann-isa",
                    )
                    yield Label("Arch")
                    yield Select(
                        [("all measured archs", ""), *_annotate_uarch_pairs()],
                        value="",
                        allow_blank=False,
                        id="ann-arch",
                        tooltip=(
                            "Pin perf to one microarch, "
                            "or aggregate across all measured archs for the chosen ISA."
                        ),
                    )
                    yield Label(UI_LABELS["aggregation"])
                    yield Select(
                        [
                            ("avg", "avg"),
                            ("median", "median"),
                            ("best", "best"),
                            ("worst", "worst"),
                        ],
                        value="avg",
                        allow_blank=False,
                        id="ann-agg",
                    )
                    yield Checkbox(UI_LABELS["toggle_perf"], value=True, id="ann-perf")
                    yield Checkbox(UI_LABELS["toggle_docs"], value=True, id="ann-docs")
                    yield Checkbox(UI_LABELS["toggle_modeled"], value=True, id="ann-modeled")
                    yield Button("Annotate", id="ann-run", variant="primary")
                    yield Button("Clear", id="ann-clear")
                with Horizontal(id="ann-panes"):
                    yield _AnnInput.code_editor(
                        self._initial_asm,
                        language=None,
                        soft_wrap=False,
                        id="ann-input",
                    )
                    yield _AnnSplitter(id="ann-splitter")
                    # markup=False: "[rax]" is a memory operand, not a style tag.
                    yield VerticalScroll(
                        _AnnOutput("", id="ann-output", markup=False), id="ann-output-wrap"
                    )
        # markup=False: these lines carry the query and error messages.
        yield Label("", id="status-label", markup=False)
        yield Label("", id="ann-status", markup=False)
        yield Footer()

    def on_mount(self) -> None:
        if not sqlite_schema_is_current():
            self._needs_update = True
            self.query_one("#status-label", Label).update(
                Content.from_markup(
                    "  Database not found or outdated. "
                    "Press [bold]y[/] to update, [bold]n[/] to quit."
                )
            )
            return
        self._needs_update = False
        self._conn = open_db()
        self._build_family_subs()
        from simdref.filters import arm_archs_from_db, sm_floors_from_db, sm_levels

        self._sm_floors = sm_floors_from_db(self._conn)
        self._arm_archs = arm_archs_from_db(self._conn)
        self._populate_category_select()
        self.query_one("#sm-chip", SmChip).levels = sm_levels(self._sm_floors.values())
        if self._initial_preset:
            self._apply_initial_preset(self._initial_preset)
        self._refresh_isa_summary()
        # Defer until first layout pass so container width is known
        self.call_after_refresh(self._refresh_sub_isa_bar)
        # Apply initial tab + annotate seed before focusing anything.
        self._apply_ann_split(self._ann_split_ratio)
        self._set_tab(self._initial_view)
        if self._initial_view == "annotate":
            # _set_tab already focused ann-input and scheduled annotate.
            return
        if self._initial_query:
            self._run_initial_query()
        else:
            self._do_search("")
            self.query_one("#search-input", Input).focus()

    def on_resize(self) -> None:
        # Reflow sub-ISA chips only when width actually changes
        container = self.query_one("#sub-isa-container", VerticalScroll)
        # Under 24 rows the chips give their rows to the results and the detail,
        # which need 15 rows with the other bars.
        height = self.size.height
        container.styles.max_height = 10 if height >= 24 else max(0, height - 15)
        # Under 17 rows the 20% cap of the results leaves only their border.
        self.query_one("#results-list").styles.max_height = None if height >= 17 else 3
        new_w = container.size.width or 0
        if new_w and new_w != getattr(self, "_last_sub_width", 0):
            self._last_sub_width = new_w
            self.call_after_refresh(self._refresh_sub_isa_bar)

    def _build_family_subs(self) -> None:
        """Build sub-ISA lists from ISA tokens present in the current DB."""
        assert self._conn is not None
        family_subs: dict[str, set[str]] = {}
        rows = self._conn.execute(
            """
            SELECT isa FROM instructions_data
            UNION ALL
            SELECT isa FROM intrinsics_data
            """
        ).fetchall()
        for row in rows:
            for raw_isa in str(row["isa"] or "").replace(",", " ").split():
                family = isa_family(raw_isa)
                sub_isa = isa_to_sub_isa(raw_isa)
                if family and sub_isa:
                    family_subs.setdefault(family, set()).add(sub_isa)
        for fam, subs in family_subs.items():
            self._family_subs[fam] = sorted(
                subs,
                key=lambda sub: (
                    FAMILY_SUB_ORDER.get(fam, []).index(sub)
                    if sub in FAMILY_SUB_ORDER.get(fam, [])
                    else len(FAMILY_SUB_ORDER.get(fam, []))
                ),
            )
        self._enabled_sub_isas = _normalize_sub_isa_selection(
            self._enabled_families, self._enabled_sub_isas, self._family_subs
        )

    def _populate_category_select(self) -> None:
        """Fill the category select from the FilterSpec category facet.

        One option per distinct category in the facet, sorted, with the
        web's default "all" row first.
        """
        from simdref.filters import load_categories_from_db

        assert self._conn is not None
        names = sorted({c.category for c in load_categories_from_db(self._conn) if c.category})
        self.query_one("#cat-select", Select).set_options(
            [("all", ""), *[(Content(name), name) for name in names]]
        )

    def _refresh_sm_chip(self) -> None:
        """Show the sm selector only while the CUDA or PTX family is on."""
        chip = self.query_one("#sm-chip", SmChip)
        chip.display = bool({"CUDA", "PTX"} & self._enabled_families)

    def _refresh_sub_isa_bar(self) -> None:
        """Rebuild the sub-ISA rows — one or more rows per enabled family.

        Fast path: when the set of (family, sub_isa) widgets hasn't
        changed, just update each SubIsaToggle's enabled state in place.
        Full remount is reserved for family-set or layout-width changes.
        """
        self._refresh_sm_chip()
        container = self.query_one("#sub-isa-container", VerticalScroll)
        current = list(container.query(SubIsaToggle))
        current_keys: set[tuple[str, str]] = set()
        for toggle in current:
            parent_row = toggle.parent
            # The family prefix label is the first child in each row.
            fam_label = parent_row.children[0] if parent_row is not None else None
            fam_text = getattr(fam_label, "content", None)
            fam = str(fam_text).split(":", 1)[0].strip() if fam_text else ""
            if fam:
                current_keys.add((fam, toggle.isa))

        needed_keys: set[tuple[str, str]] = set()
        for fam in _ISA_FAMILIES:
            if fam not in self._enabled_families or fam not in self._family_subs:
                continue
            for sub in self._family_subs[fam]:
                needed_keys.add((fam, sub))

        if current_keys == needed_keys and current:
            # Fast path — just flip enabled bits.
            for toggle in current:
                parent_row = toggle.parent
                fam_label = parent_row.children[0] if parent_row is not None else None
                fam_text = getattr(fam_label, "content", None)
                fam = str(fam_text).split(":", 1)[0].strip() if fam_text else ""
                if self._enabled_sub_isas is not None:
                    enabled = toggle.isa in self._enabled_sub_isas
                else:
                    defaults = DEFAULT_SUBS.get(fam, set())
                    enabled = toggle.isa in defaults if defaults else True
                toggle.set_enabled(enabled)
            return

        container.remove_children()

        max_width = container.size.width or 120
        label_width = 10  # width of .sub-fam-label

        for fam in _ISA_FAMILIES:
            if fam not in self._enabled_families or fam not in self._family_subs:
                continue
            subs = self._family_subs[fam]
            defaults = DEFAULT_SUBS.get(fam, set())

            # Build toggles with their approximate widths
            toggles: list[SubIsaToggle] = []
            for sub in subs:
                if self._enabled_sub_isas is not None:
                    enabled = sub in self._enabled_sub_isas
                else:
                    enabled = sub in defaults if defaults else True
                toggles.append(SubIsaToggle(sub, enabled=enabled))

            # Split into rows that fit within max_width
            row_children: list[ToggleAllLabel | SubIsaToggle] = [
                ToggleAllLabel(f"{fam}:", classes="sub-fam-label"),
            ]
            used = label_width
            for toggle in toggles:
                chip_w = len(toggle.isa) + 3  # padding + margin
                if used + chip_w > max_width and len(row_children) > 1:
                    container.mount(Horizontal(*row_children, classes="sub-isa-row"))
                    # Continuation row: indent with blank label
                    row_children = [Static(" " * label_width, classes="sub-fam-label")]
                    used = label_width
                row_children.append(toggle)
                used += chip_w
            if len(row_children) > 1:
                container.mount(Horizontal(*row_children, classes="sub-isa-row"))

    def on_unmount(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    @work
    async def _run_initial_query(self) -> None:
        """Populate results from initial query and open the first match."""
        self._do_search(self._initial_query)
        results_list = self.query_one("#results-list", ListView)
        if results_list.children:
            results_list.index = 0
            first = results_list.children[0]
            if isinstance(first, ResultItem):
                self._show_detail(first.result)
                self.query_one("#detail-scroll").focus()

    @on(Input.Changed, "#search-input")
    def on_search_changed(self, event: Input.Changed) -> None:
        self._debounced_search(event.value.strip())

    @on(Input.Submitted, "#search-input")
    def on_search_submitted(self, event: Input.Submitted) -> None:
        """Enter in search box: expand first result, collapse list, move focus."""
        if self._current_results:
            self._show_detail(self._current_results[0])
            results_list = self.query_one("#results-list", ListView)
            results_list.index = 0
            self.query_one("#detail-scroll").focus()

    @on(_ToggleChip.Toggled)
    def on_toggle_changed(self, event: _ToggleChip.Toggled) -> None:
        """Re-run search when ISA or sub-ISA filter changes."""
        toggle = event.toggle
        if isinstance(toggle, IsaToggle):
            # A hand toggle breaks the preset match: clear its button mark.
            self._set_active_preset(None)
            if toggle.enabled:
                self._enabled_families.add(toggle.family)
                # Add default subs for newly enabled family
                defaults = DEFAULT_SUBS.get(toggle.family, set())
                if defaults and self._enabled_sub_isas is not None:
                    self._enabled_sub_isas.update(defaults)
            else:
                self._enabled_families.discard(toggle.family)
                # Remove subs belonging to disabled family
                if self._enabled_sub_isas is not None:
                    fam_subs = set(self._family_subs.get(toggle.family, []))
                    self._enabled_sub_isas -= fam_subs
            self._enabled_sub_isas = _normalize_sub_isa_selection(
                self._enabled_families, self._enabled_sub_isas, self._family_subs
            )
            self._refresh_sub_isa_bar()
            self._refresh_isa_summary()
        elif isinstance(toggle, SubIsaToggle):
            all_subs = list(self.query(SubIsaToggle))
            enabled = {t.isa for t in all_subs if t.enabled}
            all_shown = {t.isa for t in all_subs}
            self._enabled_sub_isas = enabled if enabled != all_shown else None
            self._enabled_sub_isas = _normalize_sub_isa_selection(
                self._enabled_families, self._enabled_sub_isas, self._family_subs
            )
        elif isinstance(toggle, KindToggle):
            if toggle.enabled:
                self._enabled_kinds.add(toggle.kind)
            else:
                self._enabled_kinds.discard(toggle.kind)
        elif isinstance(toggle, PerfKindToggle):
            if toggle.enabled:
                self._enabled_perf_kinds.add(toggle.kind)
            else:
                self._enabled_perf_kinds.discard(toggle.kind)
            self._redraw_current_detail()
            return
        query = self.query_one("#search-input", Input).value.strip()
        if query:
            self._do_search(query)

    @on(SmChip.Changed)
    def on_sm_changed(self, event: SmChip.Changed) -> None:
        """Re-run search when the sm level filter changes."""
        self._min_sm = event.min_sm
        query = self.query_one("#search-input", Input).value.strip()
        if query:
            self._do_search(query)

    def _redraw_current_detail(self) -> None:
        """Re-render the open detail after the perf kind choice changes."""
        self._render_cache.clear()
        self._render_cache_order.clear()
        results_list = self.query_one("#results-list", ListView)
        index = results_list.index
        if index is not None and 0 <= index < len(self._current_results):
            self._show_detail(self._current_results[index])

    @on(Select.Changed, "#cat-select")
    def on_category_changed(self, event) -> None:
        """Re-run search when the category filter changes."""
        self._active_category = "" if event.value is None else str(event.value)
        query = self.query_one("#search-input", Input).value.strip()
        if query:
            self._do_search(query)

    @on(RelatedList.Opened)
    def on_related_opened(self, event) -> None:
        """Open the picked related entry in the detail pane."""
        self._show_detail(
            SearchResult(
                kind=event.entry_kind,
                key=event.entry_key,
                title=event.entry_key,
                subtitle="",
                score=0,
            )
        )

    @on(ToggleAllLabel.Clicked)
    def on_toggle_all_clicked(self, event: ToggleAllLabel.Clicked) -> None:
        """Toggle all chips in the same bar/row."""
        label = event.label
        if label.id == "isa-toggle-all":
            # A hand toggle breaks the preset match: clear its button mark.
            self._set_active_preset(None)
            toggles = list(self.query(IsaToggle))
            target = not any(t.enabled for t in toggles)
            for t in toggles:
                t.set_enabled(target)
            self._enabled_families = {t.family for t in toggles if t.enabled}
            if target:
                # Add defaults for all families
                subs: set[str] = set()
                for fam in self._enabled_families:
                    subs.update(DEFAULT_SUBS.get(fam, set()))
                self._enabled_sub_isas = subs if subs else None
            else:
                self._enabled_sub_isas = set()
            self._enabled_sub_isas = _normalize_sub_isa_selection(
                self._enabled_families, self._enabled_sub_isas, self._family_subs
            )
            self._refresh_sub_isa_bar()
            self._refresh_isa_summary()
        else:
            # Family-level sub toggle: find sibling SubIsaToggles in same row
            row = label.parent
            if row is None:
                return
            toggles = list(row.query(SubIsaToggle))
            if not toggles:
                return
            target = not any(t.enabled for t in toggles)
            for t in toggles:
                t.set_enabled(target)
            # Rebuild enabled_sub_isas from all visible toggles
            all_subs = list(self.query(SubIsaToggle))
            enabled = {t.isa for t in all_subs if t.enabled}
            self._enabled_sub_isas = enabled if enabled else set()
            self._enabled_sub_isas = _normalize_sub_isa_selection(
                self._enabled_families, self._enabled_sub_isas, self._family_subs
            )
        query = self.query_one("#search-input", Input).value.strip()
        if query:
            self._do_search(query)

    def _set_active_preset(self, name: str | None) -> None:
        """Mark one preset button active, or clear every mark on None."""
        self._active_preset = name
        for button in self.query(PresetButton):
            button.set_active(button.mode == name)

    def _isa_summary_text(self) -> str:
        """The enabled families, worded like the web's ISA button label.

        Chip families come first in family order, then the preset-only
        families by name, so the CUDA preset reads "CUDA, PTX".
        """
        if self._active_preset == "all":
            return "ISA: All"
        enabled = self._enabled_families
        chips = [f for f in _ISA_FAMILIES if f in enabled and f not in PRESET_ONLY_FAMILIES]
        preset_only = sorted(f for f in enabled if f in PRESET_ONLY_FAMILIES)
        active = chips + preset_only
        if not active:
            return "ISA: None"
        if len(active) <= 3:
            return "ISA: " + ", ".join(active)
        return f"ISA: {', '.join(active[:2])} +{len(active) - 2}"

    def _refresh_isa_summary(self) -> None:
        self.query_one("#isa-toggle-all", ToggleAllLabel).update(self._isa_summary_text())

    def _apply_preset(self, name: str, preset) -> None:
        """Set the family, sub-ISA and kind state from a named preset."""
        if name == "all":
            self._enabled_families = set(_ISA_FAMILIES)
            self._enabled_sub_isas = None
        else:
            self._enabled_families = {f for f in _ISA_FAMILIES if f in preset.families}
            preset_subs = set(preset.subs)
            subs: set[str] = set()
            for fam in self._enabled_families:
                available = set(self._family_subs.get(fam, []))
                subs.update(available & preset_subs)
            self._enabled_sub_isas = subs if subs else set()
        self._enabled_kinds = set(preset.kind)
        # The web applies the preset arm_arch facet the same way.
        self._arm_arch = frozenset(preset.arm_arch) if preset.arm_arch else None
        self._enabled_sub_isas = _normalize_sub_isa_selection(
            self._enabled_families, self._enabled_sub_isas, self._family_subs
        )
        self._set_active_preset(name)
        self._refresh_isa_summary()
        # Sync the chip visuals with the new state: a preset applied at
        # startup lands here without a click, and the chips must not keep
        # the bootstrap highlights.
        for t in self.query(IsaToggle):
            t.set_enabled(t.family in self._enabled_families)
        for t in self.query(KindToggle):
            t.set_enabled(t.kind in self._enabled_kinds)
        self._refresh_sub_isa_bar()

    def _apply_initial_preset(self, name: str) -> None:
        """Apply a named preset before first render (used for --preset CLI flag)."""
        from simdref.filters import ARCH_PRESETS

        preset = ARCH_PRESETS.get(name)
        if preset is None:
            return
        self._apply_preset(name, preset)

    @on(PresetButton.Clicked)
    def on_preset_clicked(self, event: PresetButton.Clicked) -> None:
        """Apply ISA presets — families + subs + kind in one step.

        Also persist the choice so the next ``isa`` launch lands on the same
        preset (see ``_save_last_preset`` in ``cli.py``).
        """
        from simdref.filters import ARCH_PRESETS

        try:
            from simdref.cli import _save_last_preset

            _save_last_preset(event.mode)
        except Exception:
            pass  # best-effort; must not break preset application

        preset = ARCH_PRESETS.get(event.mode) or ARCH_PRESETS["default"]
        self._apply_preset(event.mode, preset)
        query = self.query_one("#search-input", Input).value.strip()
        if query:
            self._do_search(query)

    @work(exclusive=True)
    async def _debounced_search(self, query: str) -> None:
        """Debounce search: cancel previous, wait 50ms, then search.

        Debounce is short because FTS5 returns in <5 ms for every measured
        query and @work(exclusive=True) cancels stale searches — we can
        afford to be eager without overwhelming the event loop.
        """
        import asyncio

        await asyncio.sleep(0.05)
        self._do_search(query)

    def _move_result_focus(self, delta: int) -> None:
        """Move the highlighted result up or down and refresh detail."""
        if not self._current_results:
            return
        results_list = self.query_one("#results-list", ListView)
        current_index = results_list.index if results_list.index is not None else 0
        current_index = max(0, min(current_index, len(self._current_results) - 1))
        next_index = max(0, min(current_index + delta, len(self._current_results) - 1))
        self._maybe_load_more_results(next_index)
        results_list.index = next_index
        self._show_detail(self._current_results[next_index])

    def _refine_search_from_key(self, event: events.Key) -> bool:
        """Route typing from results/detail back into the search input."""
        search_input = self.query_one("#search-input", Input)
        if event.key == "backspace":
            if not search_input.value:
                return False
            search_input.value = search_input.value[:-1]
            search_input.focus()
            search_input.cursor_position = len(search_input.value)
            self._debounced_search(search_input.value.strip())
            event.prevent_default()
            return True
        if not event.character or event.is_printable is False:
            return False
        if any(getattr(event, name, False) for name in ("ctrl", "alt", "meta")):
            return False
        # A key with a binding runs that binding (/ ? f c q j k 1-9); don't swallow it as input.
        if event.key in self.active_bindings:
            return False
        search_input.value += event.character
        search_input.focus()
        search_input.cursor_position = len(search_input.value)
        self._debounced_search(search_input.value.strip())
        event.prevent_default()
        return True

    def _catalog_counts(self) -> str:
        """Catalog counts in the web's empty-query wording."""
        assert self._conn is not None
        intrinsics = self._conn.execute("SELECT COUNT(*) FROM intrinsics_data").fetchone()[0]
        instructions = self._conn.execute("SELECT COUNT(*) FROM instructions_data").fetchone()[0]
        return f"{intrinsics} intrinsics · {instructions} instructions"

    def _show_empty_query_state(self, results_list: ListView) -> None:
        """The web start page: examples and catalog counts, not a blank list.

        The counts head the list: the docked status label hides under the
        footer, so the row is what stays visible.
        """
        counts = self._catalog_counts()
        self.query_one("#status-label", Label).update(f"  {counts}")
        results_list.append(ListItem(Static(f"  [dim]{counts}[/]", classes="empty-note")))
        for example in _EMPTY_QUERY_EXAMPLES:
            results_list.append(ExampleItem(example))

    def _run_example(self, example: str) -> None:
        """Run one example query from the empty-query state."""
        self.query_one("#search-input", Input).value = example
        self._do_search(example)

    def _do_search(self, query: str) -> None:
        results_list = self.query_one("#results-list", ListView)
        results_list.clear()
        self._current_results = []
        self._current_query = query
        self._has_more_results = False
        if not query:
            self._show_empty_query_state(results_list)
            return
        assert self._conn is not None
        results = _fts_search(
            self._conn,
            query,
            self._enabled_families,
            self._enabled_sub_isas,
            offset=0,
            limit=_INITIAL_RESULT_BATCH,
            enabled_kinds=set(self._enabled_kinds) if self._enabled_kinds else None,
            min_sm=self._min_sm,
            sm_floors=self._sm_floors,
            enabled_arm_arch=self._arm_arch,
            arm_archs=self._arm_archs,
            enabled_category=self._active_category,
        )
        _attach_row_badges(self._conn, results)
        self._current_results = results
        self._has_more_results = len(results) == _INITIAL_RESULT_BATCH
        for i, result in enumerate(results, 1):
            results_list.append(ResultItem(result, i))
        suffix = " +" if self._has_more_results else ""
        if not results:
            status_text = f"  {UI_LABELS['no_matches']} for '{query}'"
            note = self._sm_hidden_note(query)
            if note:
                results_list.append(ListItem(Static(note, classes="sm-hidden-note")))
        else:
            status_text = f"  {len(results)}{suffix} {UI_LABELS['results_for']} '{query}'"
        self.query_one("#status-label", Label).update(status_text)
        if results:
            results_list.index = 0
            self._show_detail(results[0])
            # Warm caches for the remaining top hits so arrow-key
            # navigation is instant. Exclusive group cancels stale
            # prefetches from the previous query.
            if len(results) > 1:
                self._prefetch_neighbours(list(results))

    def _sm_hidden_note(self, query: str) -> str:
        """One line naming the rows the SM filter hides. Empty shows nothing.

        The count is the pool the same query shows with the SM filter off,
        capped at _SM_HIDDEN_POOL like the web.
        """
        if not self._min_sm:
            return ""
        assert self._conn is not None
        hidden = _fts_search(
            self._conn,
            query,
            self._enabled_families,
            self._enabled_sub_isas,
            offset=0,
            limit=_SM_HIDDEN_POOL,
            enabled_kinds=set(self._enabled_kinds) if self._enabled_kinds else None,
            min_sm="",
            sm_floors=self._sm_floors,
            enabled_arm_arch=self._arm_arch,
            arm_archs=self._arm_archs,
            enabled_category=self._active_category,
        )
        return f"{len(hidden)} rows hidden by the SM filter" if hidden else ""

    def _maybe_load_more_results(self, current_index: int) -> None:
        """Load another page when navigation reaches the end of the loaded list."""
        if (
            not self._has_more_results
            or current_index < len(self._current_results) - _RESULT_PREFETCH_THRESHOLD
        ):
            return
        assert self._conn is not None
        more = _fts_search(
            self._conn,
            self._current_query,
            self._enabled_families,
            self._enabled_sub_isas,
            offset=len(self._current_results),
            limit=_RESULT_BATCH_SIZE,
            enabled_kinds=set(self._enabled_kinds) if self._enabled_kinds else None,
            min_sm=self._min_sm,
            sm_floors=self._sm_floors,
            enabled_arm_arch=self._arm_arch,
            arm_archs=self._arm_archs,
            enabled_category=self._active_category,
        )
        if not more:
            self._has_more_results = False
            return
        _attach_row_badges(self._conn, more)
        self._current_results.extend(more)
        results_list = self.query_one("#results-list", ListView)
        start = len(self._current_results) - len(more) + 1
        for i, result in enumerate(more, start):
            results_list.append(ResultItem(result, i))
        self._has_more_results = len(more) == _RESULT_BATCH_SIZE
        suffix = " +" if self._has_more_results else ""
        self.query_one("#status-label", Label).update(
            f"  {len(self._current_results)}{suffix} results for '{self._current_query}'"
        )

    @on(ListView.Selected, "#results-list")
    def on_result_selected(self, event: ListView.Selected) -> None:
        item = event.item
        if isinstance(item, ExampleItem):
            self._run_example(item.example)
            return
        if not isinstance(item, ResultItem):
            return
        self._show_detail(item.result)

    @on(ListView.Highlighted, "#results-list")
    def on_result_highlighted(self, event: ListView.Highlighted) -> None:
        item = event.item
        if not isinstance(item, ResultItem):
            return
        if item.result in self._current_results:
            self._maybe_load_more_results(self._current_results.index(item.result))
        # Only show detail if the item is in the current results list
        if item.result in self._current_results:
            self._show_detail(item.result)

    def _get_detail_record(self, kind: str, key: str, conn: sqlite3.Connection | None = None):
        """Fetch an intrinsic/instruction record with an in-session LRU.

        *conn* is optional so that workers running off the event loop can
        pass their own connection — sqlite3 Connection objects are not
        thread-safe and must not be shared across threads.
        """
        if conn is None:
            conn = self._conn
        assert conn is not None
        cache_key = (kind, key)
        cached = self._detail_cache.get(cache_key)
        if cached is not None:
            _lru_order(self._detail_cache_order, cache_key)
            return cached
        record = (
            load_intrinsic_from_db(conn, key)
            if kind == "intrinsic"
            else load_instruction_from_db(conn, key)
        )
        if record is not None:
            self._detail_cache[cache_key] = record
            _lru_order(self._detail_cache_order, cache_key)
            _lru_evict(self._detail_cache, self._detail_cache_order, self._detail_cache_cap)
        return record

    def _get_render_payload(
        self, kind: str, key: str, conn: sqlite3.Connection | None = None
    ) -> list[tuple] | None:
        """Pure-compute: return a list of mount-ready (type, args) sections.

        Returned entries are one of:
            ("static", renderable)
            ("static_markup", Text)
            ("collapsible", renderable, title, collapsed)
            ("related", title, [(kind, key, label), ...])
        Rich renderables (Panel/Table/Syntax) are immutable once built, so
        we can cache the list and rebuild the thin Static/Collapsible
        wrappers cheaply at mount time.
        """
        cache_key = (kind, key)
        cached = self._render_cache.get(cache_key)
        if cached is not None:
            _lru_order(self._render_cache_order, cache_key)
            return cached
        record = self._get_detail_record(kind, key, conn=conn)
        if record is None:
            return None
        payload = (
            self._build_intrinsic_payload(record, conn=conn)
            if kind == "intrinsic"
            else self._build_instruction_payload(record, conn=conn)
        )
        self._render_cache[cache_key] = payload
        _lru_order(self._render_cache_order, cache_key)
        _lru_evict(self._render_cache, self._render_cache_order, self._detail_cache_cap)
        return payload

    def _mount_payload(self, container, payload: list[tuple]) -> None:
        """Mount a precomputed payload list into *container*."""
        for section in payload:
            tag = section[0]
            if tag == "static":
                container.mount(Static(section[1], markup=False))
            elif tag == "static_markup":
                container.mount(Static(section[1]))
            elif tag == "collapsible":
                _, renderable, title, collapsed = section
                body = Static(renderable, markup=False)
                collapsed = collapsed and not self._all_expanded
                container.mount(Collapsible(body, title=Content(title), collapsed=collapsed))
            elif tag == "related":
                _, title, entries = section
                container.mount(
                    Collapsible(RelatedList(entries), title=Content(title), collapsed=False)
                )

    def _show_detail(self, result: SearchResult) -> None:
        """Render the detail pane for a search result.

        Fast path: if the payload is already cached, mount synchronously
        so arrow-key navigation feels instant.
        Slow path: offload DB load + Rich renderable construction onto a
        thread worker and mount via ``call_from_thread`` when done. This
        keeps the event loop responsive during first-time renders of
        large records.
        """
        detail = self.query_one("#detail-scroll", VerticalScroll)
        detail.remove_children()

        self._current_detail_token += 1
        token = self._current_detail_token

        cache_key = (result.kind, result.key)
        cached_payload = self._render_cache.get(cache_key)
        cached_record = self._detail_cache.get(cache_key)
        if cached_payload is not None and cached_record is not None:
            _lru_order(self._render_cache_order, cache_key)
            self._current_detail = cached_record
            self._mount_payload(detail, cached_payload)
            return

        self._current_detail = None
        self._render_detail_worker(result, token)

    @work(thread=True, exclusive=True, group="detail_render")
    def _render_detail_worker(self, result: SearchResult, token: int) -> None:
        """Build the detail payload off the event loop, then mount on UI.

        Opens a dedicated sqlite connection — sqlite3 Connection objects
        are not thread-safe and sharing ``self._conn`` across threads
        raises ProgrammingError.
        """
        conn = open_db()
        try:
            payload = self._get_render_payload(result.kind, result.key, conn=conn)
        finally:
            conn.close()
        if payload is None:
            return
        record = self._detail_cache.get((result.kind, result.key))

        def _mount() -> None:
            if token != self._current_detail_token:
                return
            detail = self.query_one("#detail-scroll", VerticalScroll)
            detail.remove_children()
            self._current_detail = record
            self._mount_payload(detail, payload)

        self.call_from_thread(_mount)

    @work(thread=True, exclusive=True, group="prefetch")
    def _prefetch_neighbours(self, results: list[SearchResult]) -> None:
        """Warm the detail + render caches for the top hits after a search.

        Uses a dedicated sqlite connection (see ``_render_detail_worker``
        for the thread-safety note). Skips entries already cached.
        """
        conn = open_db()
        try:
            for result in results[:8]:
                if (result.kind, result.key) in self._render_cache:
                    continue
                self._get_render_payload(result.kind, result.key, conn=conn)
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Record lookups
    # ------------------------------------------------------------------

    def _find_linked_instruction(
        self, intrinsic: IntrinsicRecord, conn: sqlite3.Connection | None = None
    ) -> InstructionRecord | None:
        if conn is None:
            conn = self._conn
        assert conn is not None
        linked = linked_instruction_records(None, intrinsic, conn=conn)
        # Prefer one with description data
        for item in linked:
            if item.description:
                return item
        return linked[0] if linked else None

    # ------------------------------------------------------------------
    # Detail rendering
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Payload builders — pure CPU work, safe to run off the event loop
    # ------------------------------------------------------------------

    def _build_intrinsic_payload(
        self, intrinsic: IntrinsicRecord, conn: sqlite3.Connection | None = None
    ) -> list[tuple]:
        payload: list[tuple] = []
        sources = record_doc_sources(intrinsic)
        meta = Table(show_header=False, box=None)
        add_literal_row(meta, "signature", intrinsic.signature or "-")
        add_literal_row(meta, "header", intrinsic.header or "-")
        add_literal_row(meta, "isa", ", ".join(intrinsic.isa) or "-")
        add_literal_row(meta, "category", category_display_text(intrinsic))
        for key in ("masking", "policy", "tail_policy", "mask_policy"):
            if intrinsic.metadata.get(key):
                add_literal_row(meta, key, intrinsic.metadata[key])
        if intrinsic.description:
            add_literal_row(meta, "description", intrinsic.description)
        if intrinsic.notes:
            add_literal_row(meta, "notes", "; ".join(intrinsic.notes))
        linked = self._find_linked_instruction(intrinsic, conn=conn)
        if linked:
            for key, value in instruction_metadata_rows(linked):
                if key == "summary":
                    continue
                if key == "category":
                    # The web labels the linked instruction's category Instr Cat.
                    key = "Instr Cat"
                add_literal_row(meta, key, value)
        # The detail metadata rows the web shows for an ACLE intrinsic.
        for label, field in (
            ("Supported", "supported_architectures"),
            ("Section", "classification_path"),
            ("Arg Prep", "argument_preparation"),
        ):
            if intrinsic.metadata.get(field):
                add_literal_row(meta, label, intrinsic.metadata[field])
        # Header source links: one per distinct URL (design D).
        for label, url in doc_source_links(sources):
            add_literal_row(meta, label, url)
        payload.append(
            ("static", Panel(meta, title=Text(f"intrinsic: {intrinsic.name}"), border_style="cyan"))
        )
        entries = self._related_instruction_entries(intrinsic, conn or self._conn)
        if entries:
            payload.append(("related", "Instructions", entries))
        if sources:
            self._append_doc_sources(payload, sources)
        if linked:
            self._append_operand_section(payload, linked)
            self._append_perf_sections(payload, linked)
        if not sources:
            if intrinsic.doc_sections:
                self._append_description_sections(
                    payload, intrinsic.doc_sections, doc_math_fields(intrinsic)
                )
            if linked and linked.description:
                self._append_description_sections(payload, linked.description)
        return payload

    def _related_instruction_entries(
        self, intrinsic: IntrinsicRecord, conn: sqlite3.Connection | None
    ) -> list[tuple[str, str, str]]:
        """Related instruction entries for an intrinsic detail, like the web."""
        if conn is not None:
            return [
                ("instruction", record.db_key, f"{record.key}  {record.summary}".strip())
                for record in linked_instruction_records(None, intrinsic, conn=conn)
            ]
        return [
            ("instruction", ref.get("key", ""), ref.get("display_key") or ref.get("key", ""))
            for ref in intrinsic.instruction_refs
            if isinstance(ref, dict) and ref.get("key")
        ]

    def _related_intrinsic_entries(
        self, item: InstructionRecord, conn: sqlite3.Connection | None
    ) -> list[tuple[str, str, str]]:
        """Related intrinsic entries for an instruction detail, like the web."""
        names = list(dict.fromkeys(item.linked_intrinsics))
        rows: dict[str, sqlite3.Row] = {}
        if conn is not None and names:
            marks = ",".join("?" for _ in names)
            rows = {
                row["name"]: row
                for row in conn.execute(
                    f"SELECT name, description FROM intrinsics_data WHERE name IN ({marks})",
                    names,
                )
            }
        entries = []
        for name in names:
            row = rows.get(name)
            description = row["description"] if row is not None else ""
            label = f"{name}  {description}".strip()
            entries.append(("intrinsic", name, label))
        return entries

    def _build_instruction_payload(
        self, item: InstructionRecord, conn: sqlite3.Connection | None = None
    ) -> list[tuple]:
        payload: list[tuple] = []
        sources = record_doc_sources(item)
        meta = Table(show_header=False, box=None)
        add_literal_row(meta, "mnemonic", item.mnemonic)
        add_literal_row(meta, "form", display_instruction_form(item.form))
        add_literal_row(meta, "isa", display_isa(item.isa))
        add_literal_row(meta, "summary", item.summary or "-")
        for key, value in metadata_and_link_rows(item, sources):
            if key in {"isa", "summary"}:
                continue
            add_literal_row(meta, key, value)
        payload.append(
            (
                "static",
                Panel(
                    meta,
                    title=Text(f"instruction: {display_instruction_title(item)}"),
                    border_style="magenta",
                ),
            )
        )
        if sources:
            self._append_doc_sources(payload, sources)
        self._append_operand_section(payload, item)
        self._append_perf_sections(payload, item)
        entries = self._related_intrinsic_entries(item, conn or self._conn)
        if entries:
            payload.append(("related", "Intrinsics", entries))
        if not sources and item.description:
            self._append_description_sections(payload, item.description)
        return payload

    def _append_operand_section(self, payload: list[tuple], item: InstructionRecord) -> None:
        # Design D: the operands entry renders only when the row has data.
        if not item.operand_details:
            return
        table = Table(header_style="bold blue")
        table.add_column("idx", width=4)
        table.add_column("rw", width=4)
        table.add_column("type", width=8)
        table.add_column("width", width=6)
        table.add_column("xtype", width=8)
        table.add_column("name", width=10)
        table.add_column("flags")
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
        payload.append(("static", Panel(table, title="operands", border_style="blue")))

    def _append_perf_sections(self, payload: list[tuple], item: InstructionRecord) -> None:
        # Design D: the perf entries render only when measurements exist.
        rows = measurement_rows(item)
        if not rows:
            return
        label_map = {
            "uarch": "microarch",
            "source_tool": "src",
            "latency": "LAT",
            "TP_loop": "CPI",
            "TP_unrolled": "CPI unroll",
            "TP_ports": "CPI ports",
            "TP": "CPI",
            "kind": "op",
        }
        for kind, group in split_perf_rows(rows):
            if kind not in self._enabled_perf_kinds:
                continue
            columns = [
                k
                for k in _MEASUREMENT_PREFERRED_ORDER
                if k not in _MEASUREMENT_EXCLUDE_KEYS and any(k in row for row in group)
            ]
            if not columns:
                continue
            border = perf_panel_border(kind)
            table = Table(header_style=f"bold {border}", expand=True)
            for col in columns:
                table.add_column(label_map.get(col, col), no_wrap=(col in ("uarch", "ports")))
            for row in sorted(group, key=lambda r: uarch_sort_key(r.get("uarch", ""))):
                cells = []
                for col in columns:
                    val = row.get(col, "-")
                    cells.append(display_uarch(str(val)) if col == "uarch" else str(val))
                add_literal_row(table, *cells)
            panel = Panel(table, title=perf_panel_title(kind), border_style=border)
            payload.append(("collapsible", panel, perf_panel_title(kind), False))
            for line in provenance_lines(group):
                payload.append(("static_markup", Text(f"  {line}", style="dim")))
        self._append_latency_pair_sections(payload, item)

    def _append_latency_pair_sections(self, payload: list[tuple], item: InstructionRecord) -> None:
        """Per-operand-pair latency under the perf tables, one panel per kind.

        Pairs come from latency_pair_rows, so a record without pair data
        adds no panel and no empty label.
        """
        label_map = {"uarch": "microarch", "latency_pairs": "LAT per pair"}
        for kind, group in split_perf_rows(latency_pair_rows(item)):
            if kind not in self._enabled_perf_kinds:
                continue
            title = f"latency per operand pair ({kind})"
            border = perf_panel_border(kind)
            table = Table(header_style=f"bold {border}", expand=True)
            for col in ("uarch", "latency_pairs"):
                table.add_column(label_map[col], no_wrap=(col == "uarch"))
            for row in sorted(group, key=lambda r: uarch_sort_key(r.get("uarch", ""))):
                add_literal_row(table, display_uarch(str(row["uarch"])), row["latency_pairs"])
            panel = Panel(table, title=title, border_style=border)
            payload.append(("collapsible", panel, title, False))

    def _append_doc_sources(self, payload: list[tuple], doc_sources: list[dict]) -> None:
        """Render the ordered C.1 doc groups in the design D order.

        One group per entry, in list order. Blocks inside a section render
        in list order too; nothing sorts them.
        """
        for entry in doc_sources:
            lang = "asm" if entry.get("source") == "ptx-isa" else "c"
            payload.append(("static", Text(doc_group_title(entry), style="bold")))
            for section in entry.get("sections") or []:
                renderable = Group(
                    *(doc_block_renderable(block, lang) for block in section.get("blocks") or [])
                )
                if section.get("heading"):
                    payload.append(
                        ("collapsible", renderable, doc_section_title(entry, section), False)
                    )
                else:
                    payload.append(("static", renderable))

    def _append_description_sections(
        self,
        payload: list[tuple],
        description: dict[str, str],
        math_fields: set[str] | frozenset[str] = frozenset(),
    ) -> None:
        # The record keeps the doc page order, the same order the web renders.
        for key, value in description.items():
            self._append_one_section(payload, key, value, math=key in math_fields)

    def _append_one_section(
        self, payload: list[tuple], title: str, body: str, math: bool = False
    ) -> None:
        lang = "tex" if math else _CODE_SECTION_LANG.get(title)
        renderable = Syntax(body, lang, theme="monokai", word_wrap=True) if lang else body
        expanded = title in _EXPANDED_SECTIONS
        payload.append(("collapsible", renderable, title, not expanded))

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------

    def action_copy_detail(self) -> None:
        """Copy current detail as plain text to system clipboard."""
        record = self._current_detail
        if record is None:
            return
        lines: list[str] = []
        if isinstance(record, IntrinsicRecord):
            lines.append(record.name)
            lines.append(record.signature)
            if record.isa:
                lines.append(f"ISA: {', '.join(record.isa)}")
            if record.category:
                lines.append(f"Category: {record.category}")
            if record.description:
                lines.append("")
                lines.append(record.description)
            if record.instructions:
                lines.append("")
                lines.append(
                    f"Instructions: {', '.join(display_instruction_form(key) for key in record.instructions)}"
                )
        elif isinstance(record, InstructionRecord):
            lines.append(display_instruction_form(record.key))
            if record.summary:
                lines.append(record.summary)
            if record.isa:
                lines.append(f"ISA: {', '.join(record.isa)}")
            if record.form:
                lines.append(f"Form: {display_instruction_form(record.form)}")
        text = "\n".join(lines)
        self._copy_to_clipboard(text)

    def _write_system_clipboard(self, text: str) -> bool:
        """Best-effort write to the OS clipboard using native tools."""
        for cmd in _clipboard_commands("write"):
            if shutil.which(cmd[0]):
                try:
                    subprocess.run(cmd, input=text.encode(), check=True, timeout=5)
                    return True
                except (subprocess.SubprocessError, OSError):
                    continue
        return self._qt_write_system_clipboard(text)

    def copy_to_clipboard(self, text: str) -> None:  # type: ignore[override]
        """Update Textual's local clipboard and mirror it to the OS clipboard."""
        super().copy_to_clipboard(text)
        self._ann_local_clipboard_valid = True
        self._write_system_clipboard(text)

    def _copy_to_clipboard(self, text: str) -> None:
        """Copy text and show a concise status notification."""
        self.copy_to_clipboard(text)
        # OSC 52 fallback — the terminal emulator writes to the system
        # clipboard. Works in most modern terminals (gnome-terminal,
        # konsole, kitty, alacritty, iTerm2, Windows Terminal) without
        # any extra tooling.
        try:
            self.notify("Copied to clipboard", severity="information", timeout=2)
            return
        except Exception:
            pass
        self.notify(
            "Copied to local clipboard",
            severity="warning",
            timeout=3,
        )

    def action_pick(self, index: int) -> None:
        """Select result by number and show its detail."""
        if index < 1 or index > len(self._current_results):
            return
        result = self._current_results[index - 1]
        results_list = self.query_one("#results-list", ListView)
        results_list.index = index - 1
        self._show_detail(result)
        self.query_one("#detail-scroll").focus()

    # ── Tab switching ───────────────────────────────────────────────
    def _current_tab(self) -> str:
        try:
            switcher = self.query_one("#view-switcher", ContentSwitcher)
            current = getattr(switcher, "current", None) or ""
        except Exception:
            return self._initial_view
        return "annotate" if current.endswith("annotate") else "search"

    def _set_tab(self, name: str) -> None:
        name = "annotate" if name == "annotate" else "search"
        try:
            switcher = self.query_one("#view-switcher", ContentSwitcher)
            switcher.current = f"view-{name}"
        except Exception:
            return
        self.refresh_bindings()
        for btn_id, active in (
            ("tab-search", name == "search"),
            ("tab-annotate", name == "annotate"),
        ):
            try:
                btn = self.query_one(f"#{btn_id}", Static)
            except Exception:
                continue
            if active:
                btn.add_class("active")
            else:
                btn.remove_class("active")
        try:
            if name == "annotate":
                self.query_one("#ann-input", TextArea).focus()
                self._schedule_annotate()
            else:
                self.query_one("#search-input", Input).focus()
        except Exception:
            pass

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        return action not in _SEARCH_TAB_ACTIONS or self._current_tab() == "search"

    def action_switch_tab(self) -> None:
        self._set_tab("search" if self._current_tab() == "annotate" else "annotate")

    def on_click(self, event: events.Click) -> None:  # pragma: no cover - UI wiring
        widget = getattr(event, "widget", None)
        tid = getattr(widget, "id", "") if widget is not None else ""
        if tid in ("tab-search", "tab-annotate"):
            self._set_tab("annotate" if tid == "tab-annotate" else "search")
            return
        if getattr(event, "button", 0) == 3 and tid in ("ann-input", "ann-output"):
            event.stop()
            self._open_ann_context_menu(tid)

    def on_mouse_down(self, event: events.MouseDown) -> None:  # pragma: no cover - UI wiring
        if getattr(event, "button", 0) != 3:
            return
        widget = getattr(event, "widget", None) or getattr(event, "control", None)
        tid = getattr(widget, "id", "") if widget is not None else ""
        if tid in ("ann-input", "ann-output"):
            event.stop()
            self._open_ann_context_menu(tid)

    def _open_ann_context_menu(self, target_id: str) -> None:
        has_sel = False
        if target_id == "ann-input":
            try:
                ta = self.query_one("#ann-input", TextArea)
                has_sel = bool(getattr(ta, "selected_text", "") or "")
            except Exception:
                has_sel = False
        self.push_screen(AnnContextMenu(target_id=target_id, has_selection=has_sel))

    def _ctx_action(self, bid: str, target_id: str) -> None:
        """Dispatcher for the right-click context menu."""
        try:
            ta = self.query_one("#ann-input", _AnnInput) if target_id == "ann-input" else None
        except Exception:
            ta = None

        if bid == "ctx-paste":
            if ta is not None:
                ta.action_paste()
                ta.focus()
            return
        if bid == "ctx-clear":
            if ta is not None:
                ta.text = ""
            try:
                out = self.query_one("#ann-output", _AnnOutput)
                out.update("")
            except Exception:
                pass
            try:
                self.query_one("#ann-status", Label).update("")
            except Exception:
                pass
            return
        if bid == "ctx-select-all":
            if ta is not None:
                try:
                    ta.action_select_all()
                except Exception:
                    text = getattr(ta, "text", "") or ""
                    if hasattr(ta, "selection"):
                        try:
                            ta.selection = ((0, 0), self._text_end(text))
                        except Exception:
                            pass
            else:
                # Output pane — "select all" means "copy all" in a TUI
                # (terminal mouse selection is limited to visible text).
                self._ann_copy_output()
            return
        if bid == "ctx-copy":
            if ta is not None:
                self._ann_copy_input(ta)
            else:
                self._ann_copy_output()
            return
        if bid == "ctx-cut":
            if ta is not None:
                self._ann_cut_input(ta)
            return

    # ── Clipboard helpers for the annotate panes ────────────────────
    def _ann_copy_input(self, ta: "_AnnInput") -> None:
        text = getattr(ta, "selected_text", "") or ""
        if not text:
            self.notify("Nothing to copy", severity="information", timeout=2)
            return
        ta.action_copy()
        try:
            self.query_one("#ann-status", Label).update(f"Copied {len(text)} chars")
        except Exception:
            pass

    def _ann_cut_input(self, ta: "_AnnInput") -> None:
        text = getattr(ta, "selected_text", "") or ""
        if not text:
            self.notify("Nothing to cut (no selection)", severity="information", timeout=2)
            return
        ta.action_cut()
        try:
            self.query_one("#ann-status", Label).update(f"Cut {len(text)} chars")
        except Exception:
            pass

    def _prepare_annotate_clipboard_for_paste(self) -> str | None:
        text = self._read_system_clipboard()
        if text is not None:
            if not text:
                self.notify("Clipboard is empty", severity="information", timeout=2)
                return None
            self._clipboard = text
            self._ann_local_clipboard_valid = False
            return text
        local = self.clipboard
        if self._ann_local_clipboard_valid and local:
            return local
        self.notify("Paste failed: clipboard is unavailable", severity="warning", timeout=4)
        return None

    def _ann_copy_output(self) -> None:
        try:
            out = self.query_one("#ann-output", _AnnOutput)
        except Exception:
            return
        text = str(out.content)
        if not text:
            self.notify("Nothing to copy", severity="information", timeout=2)
            return
        self._copy_to_clipboard(text)
        try:
            self.query_one("#ann-status", Label).update(f"Copied {len(text)} chars")
        except Exception:
            pass

    @staticmethod
    def _text_end(text: str) -> tuple[int, int]:
        if not text:
            return (0, 0)
        lines = text.split("\n")
        return (len(lines) - 1, len(lines[-1]))

    # ── Annotate pane ───────────────────────────────────────────────
    def _annotate_options(self):
        from simdref.annotate import AnnotateOptions

        def _sel(widget_id: str, fallback: str) -> str:
            try:
                v = self.query_one(f"#{widget_id}", Select).value
            except Exception:
                return fallback
            return "" if v is None else str(v)

        def _chk(widget_id: str, fallback: bool) -> bool:
            try:
                return bool(self.query_one(f"#{widget_id}", Checkbox).value)
            except Exception:
                return fallback

        isa = _sel("ann-isa", "x86")
        return AnnotateOptions(
            performance=_chk("ann-perf", True),
            docs=_chk("ann-docs", True),
            arch=_sel("ann-arch", "") or None,
            agg=_sel("ann-agg", "avg") or "avg",
            isa=isa or "auto",
            include_modeled=_chk("ann-modeled", True),
            block=False,
            unknown="mark",
            fmt="sa",
        ), isa

    def _schedule_annotate(self, delay: float = 0.35) -> None:
        if self._annotate_debounce_timer is not None:
            try:
                self._annotate_debounce_timer.stop()
            except Exception:
                pass
            self._annotate_debounce_timer = None
        try:
            self._annotate_debounce_timer = self.set_timer(delay, self._run_annotate)
        except Exception:
            self._run_annotate()

    def _run_annotate(self) -> None:
        from simdref.annotate import annotate_stream

        try:
            ta = self.query_one("#ann-input", TextArea)
            out = self.query_one("#ann-output", Static)
            status = self.query_one("#ann-status", Label)
        except Exception:
            return
        text = getattr(ta, "text", "") or ""
        if not text.strip():
            out.update("")
            status.update("")
            return
        opts, _isa = self._annotate_options()
        if self._conn is None:
            self._conn = open_db()
        try:
            lines = text.splitlines(keepends=True)
            rendered = "".join(annotate_stream(lines, opts=opts, conn=self._conn))
        except Exception as exc:  # pragma: no cover - defensive
            status.update(f"error: {exc}")
            return
        out.update(rendered)
        # Count known/unknown from rendered output for a quick status line.
        known = sum(1 for ln in rendered.splitlines() if " # " in ln and "# ??" not in ln)
        unknown = rendered.count("# ??")
        status.update(f"annotated {known} / {known + unknown}  ({unknown} unknown)")

    @on(Button.Pressed, "#ann-run")
    def _on_ann_run(self, event) -> None:
        self._run_annotate()

    @on(Button.Pressed, "#ann-clear")
    def _on_ann_clear(self, event) -> None:
        try:
            self.query_one("#ann-input", TextArea).text = ""
            self.query_one("#ann-output", Static).update("")
            self.query_one("#ann-status", Label).update("")
        except Exception:
            pass

    @on(TextArea.Changed, "#ann-input")
    def _on_ann_input_changed(self, event) -> None:
        self._schedule_annotate()

    def on_paste(self, event: events.Paste) -> None:
        focused = self.focused
        if getattr(focused, "id", None) != "ann-input":
            return
        try:
            self.query_one("#ann-status", Label).update(f"Pasted {len(event.text)} chars")
        except Exception:
            pass
        # Textual enables bracketed paste for supported terminals, so native
        # terminal paste arrives here as one logical payload. Back off the
        # debounce slightly for larger payloads to avoid re-render churn.
        self._schedule_annotate(delay=0.75 if len(event.text) > 5000 else 0.35)

    @on(Checkbox.Changed, "#ann-perf, #ann-docs, #ann-modeled")
    def _on_ann_checkbox_changed(self, event) -> None:
        self._schedule_annotate(delay=0.05)

    @on(Select.Changed, "#ann-isa, #ann-arch, #ann-agg")
    def _on_ann_select_changed(self, event) -> None:
        self._schedule_annotate(delay=0.05)

    # ── Annotate split-pane resize ──────────────────────────────────
    def _apply_ann_split(self, ratio: float) -> None:
        ratio = max(0.1, min(0.9, ratio))
        self._ann_split_ratio = ratio
        left = max(1, int(round(ratio * 100)))
        right = max(1, 100 - left)
        try:
            self.query_one("#ann-input").styles.width = f"{left}fr"
            self.query_one("#ann-output-wrap").styles.width = f"{right}fr"
        except Exception:
            pass

    @on(_AnnSplitter.Moved)
    def _on_ann_split_moved(self, event: "_AnnSplitter.Moved") -> None:
        self._apply_ann_split(event.ratio)

    def action_ann_split(self, delta: float) -> None:
        if self._current_tab() != "annotate":
            return
        self._apply_ann_split(self._ann_split_ratio + float(delta))

    def action_focus_search(self) -> None:
        if self._current_tab() != "search":
            self._set_tab("search")
            return
        self.query_one("#search-input", Input).focus()

    def action_back(self) -> None:
        detail = self.query_one("#detail-scroll", VerticalScroll)
        if detail.children:
            detail.remove_children()
            self.query_one("#results-list", ListView).focus()
        else:
            self.query_one("#search-input", Input).focus()

    def action_toggle_all(self) -> None:
        self._all_expanded = not self._all_expanded
        for section in self.query(Collapsible):
            section.collapsed = not self._all_expanded

    def action_show_help(self) -> None:
        """Open a modal screen listing all active keybindings."""
        self.push_screen(HelpScreen(self.BINDINGS))

    def action_list_cursor_down(self) -> None:
        """vim-style j: advance the results list when it (or the detail pane) has focus."""
        try:
            results = self.query_one("#results-list", ListView)
        except Exception:
            return
        focused = self.focused
        if not isinstance(focused, (ListView, VerticalScroll)):
            return
        results.action_cursor_down()

    def action_list_cursor_up(self) -> None:
        """vim-style k: step the results list back."""
        try:
            results = self.query_one("#results-list", ListView)
        except Exception:
            return
        focused = self.focused
        if not isinstance(focused, (ListView, VerticalScroll)):
            return
        results.action_cursor_up()

    def on_key(self, event: events.Key) -> None:
        if getattr(self, "_needs_update", False):
            if event.key == "y":
                event.prevent_default()
                self._run_update()
            elif event.key in ("n", "q"):
                event.prevent_default()
                self.exit(1)
            return

        # '?' always opens the help modal, even when the search Input has
        # focus (Input's character-capture runs before App-level priority
        # bindings). BUT skip this when the annotate TextArea is focused —
        # pasted asm/text legitimately contains '?' and swallowing it would
        # break paste.
        if (
            event.character == "?"
            and not isinstance(self.screen, HelpScreen)
            and not isinstance(self.focused, TextArea)
        ):
            event.prevent_default()
            event.stop()
            self.action_show_help()
            return

        focused = self.focused
        if self._current_tab() == "search" and isinstance(focused, (ListView, VerticalScroll)):
            if self._refine_search_from_key(event):
                return

    def _qt_read_system_clipboard(self) -> str | None:
        script = (
            "import sys\n"
            "from PyQt6.QtGui import QGuiApplication\n"
            "app = QGuiApplication([])\n"
            "sys.stdout.write(app.clipboard().text())\n"
        )
        try:
            proc = subprocess.run(
                [sys.executable, "-c", script],
                capture_output=True,
                timeout=5,
            )
        except (subprocess.SubprocessError, OSError):
            return None
        if proc.returncode != 0:
            return None
        return proc.stdout.decode(errors="replace")

    def _qt_write_system_clipboard(self, text: str) -> bool:
        script = (
            "import sys\n"
            "from PyQt6.QtCore import QTimer\n"
            "from PyQt6.QtGui import QGuiApplication\n"
            "app = QGuiApplication([])\n"
            "app.clipboard().setText(sys.stdin.read())\n"
            "QTimer.singleShot(50, app.quit)\n"
            "app.exec()\n"
        )
        try:
            proc = subprocess.run(
                [sys.executable, "-c", script],
                input=text.encode(),
                timeout=5,
            )
        except (subprocess.SubprocessError, OSError):
            return False
        return proc.returncode == 0

    def _read_system_clipboard(self) -> str | None:
        """Read the system clipboard via the first available tool.

        On Wayland, avoid xclip/xsel as the primary source because they often
        see only the X11 clipboard. The Qt backend is the last resort.
        """
        for cmd in _clipboard_commands("read"):
            if not shutil.which(cmd[0]):
                continue
            try:
                proc = subprocess.run(cmd, capture_output=True, timeout=15)
            except (subprocess.SubprocessError, OSError):
                continue
            return proc.stdout.decode(errors="replace")
        return self._qt_read_system_clipboard()

    @work(thread=True)
    def _run_update(self) -> None:
        from simdref.ingest import build_catalog
        from simdref.storage import build_sqlite, save_catalog

        def _status(msg: str) -> None:
            self.call_from_thread(
                self.query_one("#status-label", Label).update,
                f"  {msg}",
            )

        _status("Fetching data and parsing...")
        catalog = build_catalog(include_sdm=False, status=_status)
        _status(f"Saving catalog ({len(catalog.intrinsics)} intrinsics)...")
        save_catalog(catalog)
        _status("Building search database...")
        build_sqlite(catalog)
        self._needs_update = False
        self._conn = open_db()
        # Purge stale caches — row contents may have shifted.
        self._detail_cache.clear()
        self._detail_cache_order.clear()
        self._render_cache.clear()
        self._render_cache_order.clear()

        def _finish() -> None:
            self._build_family_subs()
            self.call_after_refresh(self._refresh_sub_isa_bar)
            self.query_one("#status-label", Label).update(
                f"  Updated: {len(catalog.intrinsics)} intrinsics, {len(catalog.instructions)} instructions"
            )
            self.query_one("#search-input", Input).focus()

        self.call_from_thread(_finish)


def run_tui(
    initial_query: str = "",
    initial_preset: str | None = None,
    *,
    initial_view: str = "search",
    initial_asm: str = "",
) -> int:
    """Launch the interactive Textual TUI."""
    app = SimdrefApp(
        initial_query=initial_query,
        initial_preset=initial_preset,
        initial_view=initial_view,
        initial_asm=initial_asm,
    )
    app.run()
    return 0
