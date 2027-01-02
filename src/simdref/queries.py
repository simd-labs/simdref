"""Shared record-linking and lookup helpers.

Functions here resolve relationships between intrinsics and instructions,
optionally using a SQLite connection for fast lookups or falling back to
in-memory catalog scans.  They are used by the CLI, LSP, and man-page
modules.
"""

from __future__ import annotations

import sqlite3
from typing import TYPE_CHECKING

from simdref.perf import _is_numeric, best_numeric, record_iclass, variant_perf_summary
from simdref.perf_sources.merge import donor_source_kinds
from simdref.storage import load_instruction_from_db


def filter_arch_details_by_source_kind(
    arch_details: dict[str, dict[str, object]],
    source_kind: str,
) -> dict[str, dict[str, object]]:
    """Drop ``arch_details`` entries whose provenance does not match.

    ``"any"`` (or empty) keeps everything; ``"measured"`` / ``"modeled"``
    keep entries holding a value of that kind. Each field counts under its
    own source (a borrowed latency under its ``latency_source`` donor), so
    a mixed slot matches both kinds. Legacy entries without a
    ``source_kind`` key are treated as measured.
    """
    if source_kind in ("", "any"):
        return arch_details
    kept: dict[str, dict[str, object]] = {}
    for core, details in arch_details.items():
        if source_kind in donor_source_kinds(details):
            kept[core] = details
    return kept


if TYPE_CHECKING:
    from simdref.models import Catalog, InstructionRecord, IntrinsicRecord


def linked_instruction_records(
    catalog: Catalog | None,
    intrinsic: IntrinsicRecord,
    conn: sqlite3.Connection | None = None,
    cache: dict[str, object] | None = None,
) -> list[InstructionRecord]:
    """Return instruction records linked to *intrinsic*.

    When *conn* is provided, performs fast DB lookups by instruction key.
    Otherwise falls back to scanning ``catalog.instructions``. Pass *cache*
    to share already-loaded records with the caller and skip repeat queries.
    """
    ref_keys = [
        ref.get("key", "").strip()
        for ref in intrinsic.instruction_refs
        if isinstance(ref, dict) and ref.get("key", "").strip()
    ]
    if conn is not None:
        linked: list[InstructionRecord] = []
        # Several special register reads name one instruction.
        keys = list(dict.fromkeys(ref_keys or intrinsic.instructions))
        for instruction_key in keys:
            instruction = cache.get(instruction_key) if cache is not None else None
            if instruction is None:
                instruction = load_instruction_from_db(conn, instruction_key)
                if instruction is not None and cache is not None:
                    cache[instruction_key] = instruction
            if instruction is not None:
                linked.append(instruction)
        return linked
    if catalog is None:
        return []
    return [
        instruction
        for instruction in catalog.instructions
        if intrinsic.name in instruction.linked_intrinsics
    ]


def build_intrinsic_instruction_index(
    catalog: Catalog,
) -> dict[str, list[InstructionRecord]]:
    """Invert ``catalog.instructions`` into an ``intrinsic name → instructions`` map.

    One linear pass replaces per-intrinsic scans of the instruction list,
    turning ``O(intrinsics × instructions)`` into ``O(intrinsics + instructions)``.
    """
    index: dict[str, list[InstructionRecord]] = {}
    for instruction in catalog.instructions:
        for name in instruction.linked_intrinsics:
            index.setdefault(name, []).append(instruction)
    return index


def _rows_from_linked_instructions(
    linked: list[InstructionRecord],
) -> list[dict]:
    rows: list[dict] = []
    for instruction in linked:
        if instruction.metrics:
            for arch, values in sorted(instruction.metrics.items()):
                row = {"instruction": instruction.title, "uarch": arch}
                row.update(values)
                rows.append(row)
        else:
            rows.append(
                {
                    "instruction": instruction.title,
                    "uarch": "-",
                    "latency": "-",
                    "throughput": "-",
                    "uops": "-",
                    "ports": "-",
                }
            )
    return rows


def instruction_rows_for_intrinsic_indexed(
    linked: list[InstructionRecord],
) -> list[dict]:
    """Build per-microarchitecture metric rows from a prebuilt linked list."""
    return _rows_from_linked_instructions(linked)


def intrinsic_perf_summary_runtime(
    conn: sqlite3.Connection,
    intrinsic: IntrinsicRecord,
    instruction_map: dict[str, object],
) -> tuple[str, str]:
    """Return ``(best_latency, best_cpi)`` across linked instruction variants.

    Resolves linked instructions via *instruction_map* (populated during
    search) and falls back to ``load_instruction_from_db`` for cache misses.
    """
    linked = linked_instruction_records(None, intrinsic, conn, cache=instruction_map)
    if not linked:
        return "-", "-"
    perf_pairs = [
        variant_perf_summary(record.arch_details, record_iclass(record), record.operand_details)
        for record in linked
    ]
    # A row without a plain number gives its "min-max" range; the low end is the best.
    # A core can also have a word such as "variable" or "ucode" as its latency.
    lat = best_numeric([lat.partition("-")[0] for lat, _ in perf_pairs if lat not in {"-", ""}])
    cpi = best_numeric([cpi.partition("-")[0] for _, cpi in perf_pairs if cpi not in {"-", ""}])
    if _is_numeric(lat):
        lat = str(float(lat)).rstrip("0").rstrip(".")
    return lat, f"{float(cpi):.2f}" if _is_numeric(cpi) else cpi
