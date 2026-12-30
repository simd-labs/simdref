"""Shared performance-metric extraction helpers.

Functions in this module extract latency, throughput (cycles-per-instruction),
and other microarchitecture-level performance data from the nested
``arch_details`` dictionaries stored on :class:`~simdref.models.InstructionRecord`.

They are consumed by the CLI, LSP, web-export, and man-page modules so
that the extraction logic lives in exactly one place.

Each ``arch_details[core]`` entry may carry provenance keys added by the
ingesters (``source``, ``source_kind``, ``source_version``, ``applies_to``,
``citation_url``). ``source_kind`` is either ``"measured"`` or
``"modeled"``; when absent it defaults to ``"measured"`` for compatibility
with the original uops.info rows which are measured.
"""

from __future__ import annotations

from typing import Any, NamedTuple

from simdref.perf_sources.cores import core_architecture
from simdref.perf_sources.merge import SOURCE_UOPS_INFO, field_kind, field_source

# x86 vendor sets mirror the web's current labels so old rows keep the same
# group names. Non-x86 cores group by architecture, never by a fixed vendor.
_X86_SERVER_CORES = {"EMR", "CLX", "SKX", "CNL"}


def perf_family_label(uarch: str) -> str:
    """Vendor/family label for a perf-group header, per core_architecture.

    Returns "" when the core is unknown so callers show no label rather
    than guess one.
    """
    if not uarch:
        return ""
    core = uarch.strip().upper()
    if core.startswith("ZEN"):
        return "AMD"
    if core in _X86_SERVER_CORES:
        return "Intel Server"
    architecture = core_architecture(uarch)
    if architecture is None:
        return ""
    if architecture == "x86":
        return "Intel Client"
    if architecture == "aarch64":
        return "Arm"
    if architecture == "riscv":
        return "RISC-V"
    return ""


class PerfValue(NamedTuple):
    """A labeled performance value.

    ``value`` is the cycle-count string (``"-"`` when missing).
    ``source_kind`` is ``"measured"`` or ``"modeled"``.
    ``core`` is the microarchitecture id the value came from (empty when none).
    """

    value: str
    source_kind: str
    core: str

    def __str__(self) -> str:
        return self.value


MISSING_PERF = PerfValue("-", "", "")


def _is_numeric(value: str) -> bool:
    """Check if a string is a non-negative number (integer or decimal)."""
    if not value:
        return False
    parts = value.split(".", 1)
    return all(p.isdigit() for p in parts) and parts[0] != ""


def latency_cycle_values(latencies: list[dict[str, Any]]) -> list[str]:
    """Collect unique cycle-count strings from a list of latency dicts.

    Each *latency* dict may contain keys like ``cycles``, ``cycles_mem``,
    ``cycles_addr``, or ``cycles_addr_index``. uops.info divide/sqrt
    measurements carry a ``min_cycles`` / ``max_cycles`` pair instead (and
    ``_mem`` / ``_addr`` / ``_addr_index`` variants); a pair renders as one
    range string (``"13"`` when equal, ``"13-15"`` otherwise). Values are
    collected in order, skipping duplicates.

    Returns:
        De-duplicated list of cycle-count strings (may be empty).
    """
    values: list[str] = []
    for latency in latencies:
        mem_is_upper = latency.get("cycles_mem_is_upper_bound") == "1"
        for key in ("cycles", "cycles_mem", "cycles_addr", "cycles_addr_index"):
            value = latency.get(key)
            if not value:
                continue
            if key == "cycles_mem" and mem_is_upper and _is_numeric(value) and float(value) == 0:
                # uops.info convention: cycles_mem=0 with the upper-bound flag
                # is a "not measured" marker, not a real zero-cycle latency.
                continue
            if value not in values:
                values.append(value)
        for suffix in ("", "_mem", "_addr", "_addr_index"):
            low = latency.get("min_cycles" + suffix, "")
            high = latency.get("max_cycles" + suffix, "")
            if not low and not high:
                continue
            low_only = low or high
            if (
                suffix == "_mem"
                and latency.get("min_cycles_mem_is_upper_bound") == "1"
                and _is_numeric(low_only)
                and float(low_only) == 0
            ):
                # Same not-measured convention as cycles_mem=0 above.
                continue
            value = f"{low}-{high}" if low and high and low != high else low_only
            if value not in values:
                values.append(value)
    return values


_ADDRESS_VALUE_KEYS = (
    "cycles_addr",
    "cycles_addr_index",
    "min_cycles_addr",
    "max_cycles_addr",
    "min_cycles_addr_index",
    "max_cycles_addr_index",
)


def _starts_at_address(latency: dict[str, Any]) -> bool:
    """True when the pair stores an address-path cycle value."""
    return any(latency.get(key) for key in _ADDRESS_VALUE_KEYS)


def _dependency_pairs(
    details: dict[str, Any], operands: list[dict[str, Any]] | None
) -> list[dict[str, Any]]:
    """The operand pairs of one row that :func:`latency_bounds` reads."""
    write_only = {
        str(op.get("idx")) for op in operands or [] if op.get("w") == "1" and op.get("r") != "1"
    }
    kept = [
        lat
        for lat in details.get("latencies") or []
        if str(lat.get("start_op")) not in write_only or _starts_at_address(lat)
    ]
    flags = {str(op.get("idx")) for op in operands or [] if op.get("type") == "flags"}
    return [
        lat
        for lat in kept
        if str(lat.get("target_op")) not in flags and latency_cycle_values([lat])
    ] or kept


def latency_bounds(
    details: dict[str, Any], operands: list[dict[str, Any]] | None = None
) -> tuple[str, str] | None:
    """Whole-instruction latency of one row as ``(low, high)`` cycle strings.

    A pair that starts at a write-only operand (``w`` without ``r`` in
    *operands*) carries no input dependency, often a stored ``0``, so the
    pick skips it. The address path is the exception: a pair whose value
    comes from ``cycles_addr`` or ``cycles_addr_index`` starts at the base
    and index registers, which every memory access reads. Such a pair
    counts as read-start whatever the memory operand flags say. When no
    kept pair has data, the function returns ``None`` and the caller keeps
    its own value. A pair that ends at the flags counts only when no other
    result has data: a register chain never waits for the flags, which
    ``SHL (R64, CL)`` on Zen 4 writes 15 cycles after the register.
    ``high`` is the largest value over the remaining pairs, memory and
    address paths included. ``low`` is the smallest lower bound when a
    pair stores a ``min-max`` range, else ``high``. Returns ``None`` when
    no pair has a numeric value.
    """
    spans: list[tuple[str, str]] = []
    for value in latency_cycle_values(_dependency_pairs(details, operands)):
        low, _, high = str(value).partition("-")
        high = high or low
        if _is_numeric(low) and _is_numeric(high):
            spans.append((low, high))
    if not spans:
        return None
    high_max = max((high for _, high in spans), key=float)
    if any(low != high for low, high in spans):
        return min((low for low, _ in spans), key=float), high_max
    return high_max, high_max


def latency_split(
    details: dict[str, Any], operands: list[dict[str, Any]] | None
) -> tuple[float | None, bool]:
    """What the value of :func:`latency_bounds` measures on a memory form.

    Returns ``(register latency, store forward)``. The first is set when the
    value comes from the load and a register source has a smaller latency.
    The second is true when the value is a store plus the load that reads it
    back, the only way to time a store.
    """
    bounds = latency_bounds(details, operands)
    memory = {str(op.get("idx")) for op in operands or [] if op.get("type") == "mem"}
    if bounds is None or not memory:
        return None, False

    def largest(skip: tuple[str, ...]) -> float:
        kept = [
            lat
            for lat in details.get("latencies") or []
            if not any(str(lat.get(end)) in memory for end in skip)
        ]
        found = latency_bounds({"latencies": kept}, operands)
        return float(found[1]) if found else -1.0

    if largest(("target_op",)) < float(bounds[1]):
        return None, True
    register = largest(("start_op", "target_op"))
    return (register if 0 <= register < float(bounds[1]) else None), False


def latency_by_source(
    details: dict[str, Any], operands: list[dict[str, Any]] | None
) -> dict[str, float | None]:
    """The largest latency from each register or flags source, by operand ``idx``.

    A pair that ends in memory times a store and does not count. None marks a
    source whose largest value is only an upper bound.
    """
    types = {str(op.get("idx")): op.get("type") for op in operands or []}
    pairs = [
        lat
        for lat in details.get("latencies") or []
        if types.get(str(lat.get("target_op"))) != "mem"
    ]
    found: dict[str, tuple[float, bool]] = {}
    for lat in _dependency_pairs({"latencies": pairs}, operands):
        start = str(lat.get("start_op"))
        if types.get(start) not in ("reg", "flags"):
            continue
        exact = "1" not in (lat.get(f"{key}_is_upper_bound") for key in ("cycles", "max_cycles"))
        for value in latency_cycle_values([lat]):
            high = value.rpartition("-")[2]
            if _is_numeric(high):
                found[start] = max(found.get(start, (0.0, False)), (float(high), exact))
    return {start: high if exact else None for start, (high, exact) in found.items()}


def same_register_details(details: dict[str, Any]) -> dict[str, Any]:
    """The row for a line that names one register in both sources (``xor eax, eax``).

    uops.info times that case apart in the ``*_same_reg`` fields. A zero idiom
    has no port there, so the ports of the normal case are dropped.
    """

    def pick(row: dict[str, Any]) -> dict[str, Any]:
        same = {k.removesuffix("_same_reg"): v for k, v in row.items() if k.endswith("_same_reg")}
        return row | same

    measurement = details.get("measurement") or {}
    if "uops_same_reg" in measurement:
        measurement = {k: v for k, v in measurement.items() if k not in ("ports", "TP_ports")}
    return details | {
        "latencies": [pick(lat) for lat in details.get("latencies") or []],
        "measurement": pick(measurement),
    }


def best_numeric(values: list[str]) -> str:
    """Return the smallest numeric string from *values*, or ``"-"`` if empty.

    Non-numeric entries (e.g. ``"variable"``) are ignored when a numeric
    alternative exists.  If every entry is non-numeric the first value is
    returned as-is.
    """
    if not values:
        return "-"
    numeric = [v for v in values if _is_numeric(str(v))]
    if numeric:
        return min(numeric, key=lambda v: float(v))
    return values[0]


# Upstream uops.info measures CALL/JMP/RET forms inside a call/ret loop
# harness.  There ``uops`` and the ``TP_unrolled``/``TP_loop`` figures
# describe the whole harness rather than the single measured instruction:
# RET_NEAR on SNB reports ``uops=3``, ``TP_unrolled=33.80`` and the loop
# port string.  The vendor XML names those rows in the ``iclass`` attribute
# (CALL_NEAR, CALL_FAR, JMP, JMP_FAR, JMPABS, RET_NEAR, RET_FAR) and the
# catalog record keeps iclass in ``metadata``, so the drop keys on it and
# touches no other row: VPCOMPRESSD (M512, K, ZMM) on ZEN4 keeps its real
# 144 uops at a measured 72.50 cycles.
_HARNESS_ICLASS_PREFIXES = ("CALL", "JMP", "RET")


def record_iclass(record: Any) -> str | None:
    """The uops.info iclass of the row, when the record carries one."""
    return (getattr(record, "metadata", None) or {}).get("iclass")


def _measurement_is_harness_contaminated(iclass: str | None) -> bool:
    """True when the iclass marks a call/ret loop harness row."""
    return bool(iclass) and str(iclass).upper().startswith(_HARNESS_ICLASS_PREFIXES)


# What the numbers of a branch assume.
BRANCH_DEPENDS = "depends on the target"
BRANCH_HANDLER = "depends on the handler"
BRANCH_RANGE = "not taken to taken"
BRANCH_PREDICTED = "if predicted"

_X86_BRANCH_CATEGORIES = frozenset({"COND_BR", "UNCOND_BR", "CALL", "RET"})
# The "group" of an Arm record.
_ARM_BRANCH_GROUPS = frozenset(
    {
        "branch_imm",
        "branch_reg",
        "compbranch",
        "compbranch_imm",
        "compbranch_regs",
        "compbranch_regs2",
        "condbranch",
        "miscbranch",
        "testbranch",
    }
)
# RISC-V records have no branch category.
_RISCV_BRANCHES = frozenset(
    {
        "beq",
        "beqi",
        "bge",
        "bgeu",
        "blt",
        "bltu",
        "bne",
        "bnei",
        "c.beqz",
        "c.bnez",
        "c.j",
        "c.jal",
        "c.jalr",
        "c.jr",
        "cm.jalt",
        "cm.jt",
        "cm.popret",
        "cm.popretz",
        "dret",
        "jal",
        "jalr",
        "mnret",
        "mret",
        "sret",
    }
)


def is_branch(record: Any) -> bool:
    """True for a branch, call or return of x86, Arm or RISC-V."""
    architecture = getattr(record, "architecture", None)
    metadata = getattr(record, "metadata", None) or {}
    if architecture == "x86":
        # XBEGIN, XEND and XABORT have a branch category and jump to no target.
        transaction = (metadata.get("iclass") or "").startswith("X")
        return metadata.get("category") in _X86_BRANCH_CATEGORIES and not transaction
    if architecture == "arm":
        return metadata.get("group") in _ARM_BRANCH_GROUPS
    return architecture == "riscv" and record.mnemonic in _RISCV_BRANCHES


def is_trap(record: Any) -> bool:
    """True for an instruction that enters a handler or a system call, such as ``int`` or ``svc``."""
    architecture = getattr(record, "architecture", None)
    metadata = getattr(record, "metadata", None) or {}
    if architecture == "x86":
        undefined = (metadata.get("iclass") or "").startswith("UD")
        return metadata.get("category") in ("INTERRUPT", "SYSCALL", "SYSRET") or undefined
    if architecture == "arm":
        return metadata.get("group") in ("exception", "perm_undef")
    return architecture == "riscv" and record.mnemonic in ("ecall", "ebreak", "c.ebreak")


def is_jcc(record: Any) -> bool:
    """True for an x86 conditional jump on the flags."""
    iclass = record_iclass(record) or ""
    return (
        record.metadata.get("category") == "COND_BR"
        and iclass.startswith("J")
        and iclass != "JRCXZ"
    )


def branch_note(record: Any, cores: list[str]) -> str:
    """What the numbers that *cores* give for a branch assume, "" for other rows."""
    if is_trap(record):
        return BRANCH_HANDLER
    if not is_branch(record):
        return ""
    sources: set[str] = set()
    cpis: list[str] = []
    for core in cores:
        details = (record.arch_details or {}).get(core) or {}
        if latency_bounds(details, record.operand_details) is not None:
            sources.add(field_source(details, "latencies"))
        if values := _cpi_values(details, record_iclass(record)):
            sources.add(field_source(details, "cpi"))
            cpis += values
    if is_jcc(record):
        if not sources:
            return ""  # Other cores have a number: this core is missing.
        if not all(map(_is_numeric, cpis)):
            return BRANCH_RANGE
    # A vendor or model number leaves out the cost of a wrong prediction.
    return BRANCH_PREDICTED if sources - {SOURCE_UOPS_INFO} else BRANCH_DEPENDS


def _cpi_values(details: dict[str, Any], iclass: str | None = None) -> list[str]:
    if (
        _measurement_is_harness_contaminated(iclass)
        and field_source(details, "cpi") == SOURCE_UOPS_INFO
    ):
        return []
    measurement = details.get("measurement") or {}
    for key in ("TP_loop", "TP", "TP_unrolled", "TP_ports"):
        if value := measurement.get(key):
            return [value]
    return []


def _best_labeled(
    arch_details: dict[str, dict[str, Any]],
    value_fn,
    field: str,
    kind_filter: str | None = None,
) -> PerfValue:
    """Return the lowest numeric value across arch entries, with provenance.

    *value_fn* is called on each ``details`` dict and must return a list of
    candidate cycle-count strings. A ``"MIN-MAX"`` range counts with its MAX.
    When *kind_filter* is ``"measured"`` or ``"modeled"`` only entries whose
    *field* has that kind are considered.
    """
    best: tuple[float, str, str, str] | None = None
    first_non_numeric: PerfValue | None = None
    for core, details in arch_details.items():
        kind = field_kind(details, field)
        if kind_filter is not None and kind != kind_filter:
            continue
        for value in value_fn(details):
            value_str = str(value)
            high = value_str.rpartition("-")[2]
            if _is_numeric(high):
                numeric = float(high)
                if best is None or numeric < best[0]:
                    best = (numeric, value_str, kind, core)
            elif first_non_numeric is None:
                first_non_numeric = PerfValue(value_str, kind, core)
    if best is not None:
        return PerfValue(best[1], best[2], best[3])
    if first_non_numeric is not None:
        return first_non_numeric
    return MISSING_PERF


def best_latency_labeled(
    arch_details: dict[str, dict[str, Any]],
    kind_filter: str | None = None,
    operands: list[dict[str, Any]] | None = None,
) -> PerfValue:
    """Lowest LAT of :func:`perf_row_values` across arch entries.

    Prefers measured rows: if any measured row exposes a numeric latency
    it is picked over all modeled rows. Pass ``kind_filter="modeled"`` to
    select only modeled data.
    """

    def lat_values(details: dict[str, Any]) -> list[str]:
        lat, _ = perf_row_values(details, operands)
        return [] if lat == "-" else [lat]

    if kind_filter is None:
        measured = _best_labeled(arch_details, lat_values, "latencies", kind_filter="measured")
        if measured.value != "-":
            return measured
        return _best_labeled(arch_details, lat_values, "latencies", kind_filter="modeled")
    return _best_labeled(arch_details, lat_values, "latencies", kind_filter=kind_filter)


def best_cpi_labeled(
    arch_details: dict[str, dict[str, Any]],
    kind_filter: str | None = None,
    iclass: str | None = None,
) -> PerfValue:
    """Lowest cycles-per-instruction across arch entries, as a :class:`PerfValue`.

    *iclass* names the uops.info iclass of the record; a call/ret loop
    harness row loses its figures (see :func:`_cpi_values`).
    """

    def cpi_values(details: dict[str, Any]) -> list[str]:
        return _cpi_values(details, iclass)

    if kind_filter is None:
        measured = _best_labeled(arch_details, cpi_values, "cpi", kind_filter="measured")
        if measured.value != "-":
            return measured
        return _best_labeled(arch_details, cpi_values, "cpi", kind_filter="modeled")
    return _best_labeled(arch_details, cpi_values, "cpi", kind_filter=kind_filter)


def best_latency(
    arch_details: dict[str, dict[str, Any]], operands: list[dict[str, Any]] | None = None
) -> str:
    """Return the best (lowest) latency across all microarchitectures.

    Prefers measured rows over modeled rows (see :func:`best_latency_labeled`).
    """
    return best_latency_labeled(arch_details, operands=operands).value


def best_cpi(arch_details: dict[str, dict[str, Any]], iclass: str | None = None) -> str:
    """Return the best (lowest) cycles-per-instruction across all microarchitectures.

    Prefers measured rows over modeled rows (see :func:`best_cpi_labeled`).
    """
    return best_cpi_labeled(arch_details, iclass=iclass).value


def variant_perf_summary(
    arch_details: dict[str, dict[str, Any]],
    iclass: str | None = None,
    operands: list[dict[str, Any]] | None = None,
) -> tuple[str, str]:
    """Return ``(best_latency, best_cpi)`` strings for a single variant."""
    return best_latency(arch_details, operands), best_cpi(arch_details, iclass)


def perf_row_values(details: dict[str, Any], operands=None) -> tuple[str, str]:
    """Return the displayed ``(LAT, CPI)`` for one ``arch_details`` entry.

    This function is the only place that picks the displayed values of a
    perf row.

    - LAT is :func:`latency_bounds` over the operand pairs of the row:
      ``"MIN-MAX"`` when a pair stores a range, else the largest value.
      *operands* is the record's ``operand_details``.
    - CPI is the first of ``TP_loop``, ``TP``, ``TP_unrolled`` and
      ``TP_ports`` that the row has.
    """
    bounds = latency_bounds(details, operands)
    if bounds is None:
        lat = best_numeric(latency_cycle_values(details.get("latencies") or []))
    else:
        lat = bounds[1] if bounds[0] == bounds[1] else f"{bounds[0]}-{bounds[1]}"
    return lat, next(iter(_cpi_values(details)), "-")


# ---------------------------------------------------------------------------
# Latency per operand pair (uops.info start_op -> target_op detail)
# ---------------------------------------------------------------------------

_LATENCY_VALUE_KEYS = ("cycles", "cycles_mem", "cycles_addr", "cycles_addr_index")
_VECTOR_LABELS = {"128": "xmm", "256": "ymm", "512": "zmm", "64": "mm"}
_GPR_LABELS = {"32": "r32"}


def _pair_value(latency: dict[str, Any]) -> str | None:
    """One bounded cycle string for a latency entry (``"3"``, ``"3-5"``, ``"<=7"``).

    Range rows (``min_cycles``/``max_cycles``) use the same reading as
    ``latency_cycle_values``: ``"13"`` when the bounds match, ``"13-15"``
    otherwise, one bound alone when only one is present. A plain key
    flagged ``*_is_upper_bound`` gets the ``<=`` mark uops.info shows.
    Returns ``None`` when the entry has no cycle data.
    """
    mem_is_upper = latency.get("cycles_mem_is_upper_bound") == "1"
    for key in _LATENCY_VALUE_KEYS:
        value = latency.get(key)
        if value and not (
            key == "cycles_mem" and mem_is_upper and _is_numeric(value) and float(value) == 0
        ):
            if latency.get(f"{key}_is_upper_bound") == "1":
                return f"<={value}"
            return value
        lo = latency.get(f"min_{key}")
        hi = latency.get(f"max_{key}")
        if lo or hi:
            low_only = lo or hi
            if (
                key == "cycles_mem"
                and latency.get("min_cycles_mem_is_upper_bound") == "1"
                and _is_numeric(low_only)
                and float(low_only) == 0
            ):
                # Same not-measured zero convention as latency_cycle_values.
                continue
            return f"{lo}-{hi}" if lo and hi and lo != hi else low_only
    return None


def _operand_label(operands: list[dict[str, Any]] | None, idx: Any) -> str:
    """Compact operand label for a pair endpoint, matching the uops.info style.

    Register operands map by width to ``xmm``/``ymm``/``zmm``/``mm``/``r32``
    plus a zero-based number (start_op 2 -> xmm1). Other types use the raw
    type (``mem``, ``imm``, ``flags``). Unknown operands fall back to the
    raw start_op index.
    """
    idx_str = str(idx)
    for operand in operands or []:
        if str(operand.get("idx")) != idx_str:
            continue
        typ = operand.get("type") or ""
        width = str(operand.get("width") or "")
        if typ == "reg":
            base = _VECTOR_LABELS.get(width) or _GPR_LABELS.get(width) or "reg"
            if base != "reg" and idx_str.isdigit():
                return f"{base}{int(idx_str) - 1}"
            return base
        return typ or idx_str
    return idx_str


def latency_pairs(details: dict[str, Any], operands=None) -> list[dict[str, str]]:
    """Per-operand-pair latency entries for one ``arch_details`` row.

    Each entry is ``{"start", "target", "value"}`` with an optional
    ``same_reg`` key when the source row carries ``cycles_same_reg``.

    shortcut: show only the first cycle key with data (cycles, mem, addr,
    addr_index) per pair. Upgrade if a pair ever needs both.
    """
    pairs: list[dict[str, str]] = []
    for latency in details.get("latencies") or []:
        value = _pair_value(latency)
        # Only uops.info names the operands. The other sources give one latency for the form.
        if value is None or "start_op" not in latency:
            continue
        pair = {
            "start": _operand_label(operands, latency.get("start_op", "")),
            "target": _operand_label(operands, latency.get("target_op", "")),
            "value": value,
        }
        same_reg = latency.get("cycles_same_reg")
        if same_reg:
            pair["same_reg"] = same_reg
        pairs.append(pair)
    return pairs


def _pair_segment(pair: dict[str, str]) -> str:
    segment = f"{pair['value']} ({pair['start']}->{pair['target']}"
    if pair.get("same_reg"):
        segment += f", same reg {pair['same_reg']}"
    return segment + ")"


def latency_pair_text(details: dict[str, Any], operands=None) -> str:
    """Compact pair line like ``3-5 (xmm1->xmm0), <=7 (mem->xmm0)``.

    Empty when the row has no pair data, so callers show no label at all.
    """
    return ", ".join(_pair_segment(pair) for pair in latency_pairs(details, operands))
