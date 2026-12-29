"""Per-core LLVM scheduling pipeline (catalog encoding → llvm-mc → llvm-mca).

Each catalog form gives encodings of itself. ``llvm-mc`` disassembles them
for the core and ``llvm-mca --instruction-tables=full --json`` times them, so
the value belongs to the form and not to its mnemonic. A form whose encodings
disagree gets a ``min-max`` range. The result is a list
of :class:`~simdref.perf_sources.merge.PerfRow` ready for
:func:`~simdref.perf_sources.merge.merge_perf_rows`.
"""

from __future__ import annotations

import json
import random
import shutil
import subprocess
from collections.abc import Iterable
from dataclasses import replace
from typing import Any

from simdref.asm_identity import _bytes_to_words, _encoding_payload
from simdref.models import InstructionRecord
from simdref.perf_sources.cores import CoreSpec, perf_architecture
from simdref.perf_sources.llvm_mca import (
    LLVM_MCA_CITATION,
    LLVMMcaError,
    LLVMMcaUnavailable,
    cpu_flags,
    latency_text,
    mca_command,
)
from simdref.perf_sources.merge import PerfRow, fmt_cycles

# Operand bits of the encodings that time a form. The timing can depend on the
# vector length, the element size, a shift, and on equal registers.
_FILLS = {
    "arm": (
        # Rd is no source and no governing predicate.
        *(0x00220023 | q << 30 | size << 22 for q in (1, 0) for size in (2, 0, 1, 3)),
        0x40000000,  # one register in every field, immediate 0
        0x400003E3,  # the zero register as a source
    ),
    "riscv": (0x01880428,),  # vtype e64, m1 for vset*
}
# Random words reach the shifts and the forms that the words above do not decode.
_RANDOM_FILLS = 14

_COMPRESSED = ("riscv:c.", "riscv:cm.")

# LMUL and SEW of the RVV rows. Without it llvm-mca assumes LMUL 8.
_RVV_CONTEXT = "vsetvli zero, a0, e64, m1, ta, ma"


class LLVMSchedulingError(LLVMMcaError):
    """Raised when the scheduling pipeline produces unusable output.

    Subclasses :class:`LLVMMcaError` so existing ``except LLVMMcaError``
    handlers keep working.
    """


def _require(binary: str) -> str:
    path = shutil.which(binary)
    if path is None:
        raise LLVMMcaUnavailable(f"{binary!r} not found on PATH")
    return path


def _run_disassemble(
    words: Iterable[bytes], core: CoreSpec, *, executable: str
) -> dict[bytes, str]:
    """Map each encoding that *core* decodes to its llvm-mc assembly text."""
    _require(executable)
    stdin = "".join(" ".join(f"{byte:#04x}" for byte in word) + "\n" for word in words)
    cmd = [
        executable,
        f"--triple={core.llvm_triple}",
        *cpu_flags(core),
        "--disassemble",
        "--show-encoding",
    ]
    try:
        proc = subprocess.run(
            cmd,
            input=stdin,
            check=False,
            capture_output=True,
            text=True,
            timeout=300,
        )
    except (subprocess.SubprocessError, OSError) as exc:
        raise LLVMMcaUnavailable(f"{executable} failed: {exc}") from exc
    if proc.returncode != 0:
        raise LLVMSchedulingError(
            f"{executable} --disassemble failed for {core.canonical_id}: "
            f"exit={proc.returncode}; stderr={proc.stderr.strip()[:500]}"
        )
    comment = "//" if core.architecture == "aarch64" else "#"
    decoded: dict[bytes, str] = {}
    for line in proc.stdout.splitlines():
        payload = _encoding_payload(line)
        if payload:
            text = line.partition(comment)[0]
            decoded[_bytes_to_words(payload)] = " ".join(text.split())
    return decoded


def _try_mca_once(
    asm_text: str, core: CoreSpec, executable: str, timeout: float
) -> tuple[int, str, str]:
    """Run llvm-mca once and return ``(returncode, stdout, stderr)``."""
    _require(executable)
    try:
        proc = subprocess.run(
            mca_command(core, executable),
            input=asm_text,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except (subprocess.SubprocessError, OSError) as exc:
        raise LLVMMcaUnavailable(f"{executable} failed: {exc}") from exc
    return proc.returncode, proc.stdout, proc.stderr


def _merge_mca_payloads(payloads: list[dict[str, Any]]) -> dict[str, Any]:
    """Concatenate ``Instructions`` + ``InstructionInfoView`` across payloads.

    The scheduling numbers in ``--instruction-tables=full`` are
    per-instruction (no cross-instruction simulation state), so
    concatenating is safe.
    """
    if not payloads:
        return {"CodeRegions": []}
    if len(payloads) == 1:
        return payloads[0]
    merged_instructions: list[Any] = []
    merged_info: list[Any] = []
    merged_pressure: list[dict[str, Any]] = []
    template = payloads[0]
    for payload in payloads:
        regions = payload.get("CodeRegions") or []
        if not regions:
            continue
        region = regions[0]
        offset = len(merged_info)
        merged_instructions.extend(region.get("Instructions") or [])
        merged_info.extend((region.get("InstructionInfoView") or {}).get("InstructionList") or [])
        # ``ResourcePressureInfo`` entries carry a per-payload
        # ``InstructionIndex``. Re-index into the merged space so the
        # join in :func:`_pressure_by_index` stays consistent.
        for entry in (region.get("ResourcePressureView") or {}).get("ResourcePressureInfo") or []:
            if not isinstance(entry, dict):
                continue
            shifted = dict(entry)
            if isinstance(shifted.get("InstructionIndex"), int):
                shifted["InstructionIndex"] = shifted["InstructionIndex"] + offset
            merged_pressure.append(shifted)
    first_region = (template.get("CodeRegions") or [{}])[0]
    return {
        **template,
        "CodeRegions": [
            {
                **first_region,
                "Instructions": merged_instructions,
                "InstructionInfoView": {
                    **(first_region.get("InstructionInfoView") or {}),
                    "InstructionList": merged_info,
                },
                "ResourcePressureView": {
                    **(first_region.get("ResourcePressureView") or {}),
                    "ResourcePressureInfo": merged_pressure,
                },
            }
        ],
    }


def _run_mca(
    asm_text: str,
    core: CoreSpec,
    *,
    executable: str,
    timeout: float = 600.0,
) -> dict[str, Any]:
    """Run llvm-mca, recursively quarantining lines that crash it.

    llvm-mca (22.x) segfaults on a handful of weird RVV encodings even
    under ``--skip-unsupported-instructions=any`` — a known upstream
    bug. Rather than failing the whole core, we bisect the input on
    each crash, drop the single offending line, and merge the surviving
    halves' payloads.
    """
    lines = [line for line in asm_text.splitlines() if line.strip()]
    if not lines:
        return {"CodeRegions": []}

    def run_block(block: list[str]) -> dict[str, Any]:
        if not block:
            return {"CodeRegions": []}
        text = "\n".join(block) + "\n"
        rc, stdout, stderr = _try_mca_once(text, core, executable, timeout)
        if rc == 0:
            try:
                return json.loads(stdout)
            except json.JSONDecodeError as exc:
                raise LLVMSchedulingError(
                    f"{executable} emitted non-JSON for {core.canonical_id}: {exc}"
                ) from exc
        if len(block) == 1 or "no assembly instructions found" in stderr:
            # The core's model covers no line of the block, or a single line
            # crashed llvm-mca: quarantine and move on.
            return {"CodeRegions": []}
        mid = len(block) // 2
        left = run_block(block[:mid])
        right = run_block(block[mid:])
        # If a clean rerun is possible (both halves survived individually
        # but something about their combination wasn't the problem),
        # prefer the merged payload. Either way we merge what we have.
        return _merge_mca_payloads([left, right])

    return run_block(lines)


def _format_port_name(name: str) -> str:
    """Normalise raw LLVM resource names for a readable ``ports`` column.

    llvm-mca emits resources shaped like ``N1UnitV0`` or ``N1UnitD.\\x00``
    (the trailing bytes disambiguate sub-units of a replicated resource).
    We strip a short ``<vendor>Unit`` prefix when present, and then drop
    any non-printable / ``.`` suffix so ``N1UnitD.\\x00`` → ``D0``.

    Names without a recognised prefix (e.g. RISC-V ``SiFive7VA1``) are
    returned unchanged — a slightly longer label is still readable.
    """
    prefix, sep, suffix = name.partition("Unit")
    core = (
        suffix if sep and suffix and prefix and len(prefix) <= 5 and prefix[0].isupper() else name
    )
    if "." in core:
        head, _, tail = core.partition(".")
        # Map ``D.\x00`` / ``D.\x01`` → ``D0`` / ``D1`` so the column stays
        # printable and distinguishes the replicated sub-units.
        index_bytes = [b for b in tail.encode("utf-8", errors="ignore") if b < 32]
        if index_bytes:
            return f"{head}{index_bytes[0]}"
        printable_tail = "".join(ch for ch in tail if ch.isprintable() and ch != "\x00")
        return f"{head}{printable_tail}" if printable_tail else head
    return core


def _pressure_by_index(
    payload: dict[str, Any],
    payload_region: dict[str, Any],
) -> dict[int, list[tuple[str, float]]]:
    """Build ``{InstructionIndex: [(port, usage), ...]}`` from llvm-mca.

    ``TargetInfo.Resources`` lives at the payload top level, while
    ``ResourcePressureView.ResourcePressureInfo`` is per-region. Joins
    the two tables and drops entries whose ``ResourceUsage`` rounds to
    zero at two decimal places.
    """
    target_info = payload.get("TargetInfo") or payload_region.get("TargetInfo") or {}
    resources = target_info.get("Resources") or []
    view = payload_region.get("ResourcePressureView") or {}
    pressure_info = view.get("ResourcePressureInfo") or []
    result: dict[int, list[tuple[str, float]]] = {}
    for entry in pressure_info:
        if not isinstance(entry, dict):
            continue
        idx = entry.get("InstructionIndex")
        res_idx = entry.get("ResourceIndex")
        usage = entry.get("ResourceUsage")
        if not isinstance(idx, int) or not isinstance(res_idx, int):
            continue
        if not isinstance(usage, (int, float)) or round(float(usage), 2) <= 0.0:
            continue
        if res_idx < 0 or res_idx >= len(resources):
            continue
        raw_name = str(resources[res_idx] or "")
        if not raw_name:
            continue
        port = _format_port_name(raw_name)
        result.setdefault(idx, []).append((port, float(usage)))
    return result


def _format_ports(entries: list[tuple[str, float]]) -> str:
    """``[('V0', 0.5), ('V1', 0.5)]`` → ``'0.50*V0 0.50*V1'``.

    Uses uops.info's ``count*port`` convention so the ARM / RISC-V modeled
    ``ports`` column lines up with the format readers already expect from
    the x86 measured side.
    """
    return " ".join(f"{usage:.2f}*{name}" for name, usage in entries)


def _kind_label(info: dict[str, Any]) -> str:
    """Map ``mayLoad`` / ``mayStore`` flags to a compact label or ``''``."""
    may_load = bool(info.get("mayLoad"))
    may_store = bool(info.get("mayStore"))
    if may_load and may_store:
        return "load+store"
    if may_load:
        return "load"
    if may_store:
        return "store"
    return ""


def _rows_by_asm(
    payload: dict[str, Any],
    *,
    core: CoreSpec,
    mca_version: str,
) -> dict[str, PerfRow]:
    """Map each asm line of an ``llvm-mca --json`` payload to its timing.

    ``InstructionInfoView.InstructionList`` is parallel to the payload's own
    ``Instructions`` array, which leaves out the lines llvm-mca skipped.
    """
    regions = payload.get("CodeRegions") or []
    if not regions:
        return {}
    region = regions[0]
    info_list = (region.get("InstructionInfoView") or {}).get("InstructionList") or []
    pressure_by_index = _pressure_by_index(payload, region)
    rows: dict[str, PerfRow] = {}
    for idx, (asm, info) in enumerate(
        zip(region.get("Instructions") or [], info_list, strict=True)
    ):
        rthroughput = info.get("RThroughput")
        cpi = ""
        if isinstance(rthroughput, (int, float)):
            cpi = fmt_cycles(rthroughput)
        extra: dict[str, str] = {}
        num_uops = info.get("NumMicroOpcodes")
        if isinstance(num_uops, (int, float)) and num_uops > 0:
            extra["uops"] = str(int(num_uops))
        ports_str = _format_ports(pressure_by_index.get(idx, []))
        if ports_str:
            extra["ports"] = ports_str
        kind = _kind_label(info)
        if kind:
            extra["kind"] = kind
        text = " ".join(asm.split())
        rows[text] = PerfRow(
            mnemonic=text.partition(" ")[0],
            core=core.canonical_id,
            source="llvm-mca",
            source_kind="modeled",
            source_version=mca_version,
            architecture=perf_architecture(core.architecture),
            latency=latency_text(info.get("Latency")),
            cpi=cpi,
            applies_to="form",
            citation_url=LLVM_MCA_CITATION,
            extra_measurement=extra,
        )
    return rows


def _span(rows: list[PerfRow]) -> PerfRow:
    """One row for the encodings of a form: ``min-max`` where they disagree.

    The other fields, such as the ports, stay only when all encodings agree.
    """

    def span(values: list[str]) -> str:
        if "" in values:
            return ""
        low, high = min(values, key=float), max(values, key=float)
        return low if low == high else f"{low}-{high}"

    first = rows[0]
    return replace(
        first,
        latency=span([row.latency for row in rows]),
        cpi=span([row.cpi for row in rows]),
        extra_measurement={
            key: value
            for key, value in first.extra_measurement.items()
            if all(row.extra_measurement.get(key) == value for row in rows)
        },
    )


def _form_word(record: InstructionRecord, fill: int) -> bytes:
    """An encoding of *record* with its operand bits taken from *fill*."""
    word = record.enc_match | (fill & ~record.enc_mask)
    return (word & ((1 << record.enc_bits) - 1)).to_bytes(record.enc_bits // 8, "little")


def collect_core_schedule(
    core: CoreSpec,
    records: Iterable[InstructionRecord],
    *,
    mca_version: str,
    executable_mc: str = "llvm-mc",
    executable_mca: str = "llvm-mca",
) -> list[PerfRow]:
    """Time every catalog form that *core* decodes, one row for each form.

    A form that the core does not decode, or that its scheduling model does
    not cover, gets no row. :func:`ingest_compressed_rows` times the riscv
    compressed forms that print another name. A record without an encoding (the RVV policy
    variants) takes the row of the encoded form with its mnemonic.

    x86 cores return ``[]``: their data comes from uops.info. Raises
    :class:`LLVMMcaError` / :class:`LLVMMcaUnavailable` when a binary is
    missing or no form gets a value.
    """
    if core.architecture not in {"aarch64", "riscv"}:
        return []
    arch = perf_architecture(core.architecture)
    records = [record for record in records if record.architecture == arch]
    rng = random.Random(0)
    fills = (*_FILLS[arch], *(rng.getrandbits(32) for _ in range(_RANDOM_FILLS)))
    context = [_RVV_CONTEXT] if arch == "riscv" else []
    mnemonics = {r.db_key: r.mnemonic.casefold().removeprefix("c.") for r in records}

    def time_lines(asm: Iterable[str]) -> dict[str, PerfRow]:
        # The assembler rejects most lines after a movprfx, so a nop follows it.
        lines = [f"{line}\nnop" if line.startswith("movprfx") else line for line in asm]
        payload = _run_mca("\n".join([*context, *lines]), core, executable=executable_mca)
        return _rows_by_asm(payload, core=core, mca_version=mca_version)

    encoded = [record for record in records if record.enc_mask]
    timed: dict[str, dict[str, list[PerfRow]]] = {}
    for fill in fills:
        # RVV takes the element size from vtype, not from the encoding, so the
        # first word that prints the name of a riscv form is enough.
        words = {
            record.db_key: _form_word(record, fill)
            for record in encoded
            if arch == "arm" or mnemonics[record.db_key] not in timed.get(record.db_key, ())
        }
        decoded = _run_disassemble(dict.fromkeys(words.values()), core, executable=executable_mc)
        by_asm = time_lines(dict.fromkeys(decoded.values()))
        if arch == "riscv":
            # For each line that llvm-mca drops, one later line loses the vtype and
            # gets the timing of LMUL 8. The second run has no line to drop.
            by_asm = time_lines(by_asm)
        for db_key, word in words.items():
            if row := by_asm.get(decoded.get(word, "")):
                timed.setdefault(db_key, {}).setdefault(row.mnemonic, []).append(row)
    rows: dict[str, PerfRow] = {}
    for db_key, by_name in timed.items():
        # Some operand bits select another instruction: SSHR with a zero immh
        # field is MOVI. A form that never prints its own name is an alias
        # (ASRV prints asr). c.flw prints ld on riscv64, so it is no alias.
        own_name = by_name.get(mnemonics[db_key])
        if own_name or not db_key.startswith(_COMPRESSED):
            rows[db_key] = _span(own_name or next(iter(by_name.values())))
    if not rows:
        raise LLVMSchedulingError(f"no schedule rows for {core.canonical_id}")

    by_mnemonic: dict[str, PerfRow] = {}
    for record in records:
        if record.db_key in rows:
            by_mnemonic.setdefault(record.mnemonic.casefold(), rows[record.db_key])
    return [
        replace(row, mnemonic=record.mnemonic, form=record.form)
        for record in records
        if (
            row := rows.get(record.db_key)
            if record.enc_mask
            else by_mnemonic.get(record.mnemonic.casefold())
        )
    ]
