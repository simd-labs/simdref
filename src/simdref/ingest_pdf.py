"""PDF enrichment acquisition, caching, and merge helpers."""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path
from typing import Callable

import msgpack

from simdref.models import InstructionRecord
from simdref.pdfrefs import apply_legacy_pdf_metadata, normalize_pdf_refs
from simdref.pdfparse.registry import get_pdf_source
from simdref.pdfparse.types import PdfDescriptionPayload, PdfEnrichmentResult, PdfSourceSpec
from simdref.storage import ensure_dir


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


@lru_cache(maxsize=None)
def pdf_parser_signature(source_id: str) -> str:
    spec = get_pdf_source(source_id)
    hasher = hashlib.sha256()
    for path in spec.signature_paths:
        hasher.update(path.read_bytes())
    return hasher.hexdigest()


def _load_cached_pdf_source(
    spec: PdfSourceSpec,
    pdf_path: Path,
    *,
    cache_path: Path | None = None,
    status: Callable[[str], None] | None = None,
) -> PdfEnrichmentResult | None:
    cache_path = cache_path or spec.cache_path
    if not cache_path.exists():
        return None
    try:
        payload = msgpack.unpackb(cache_path.read_bytes(), raw=False)
    except Exception:
        return None
    if payload.get("cache_version") != spec.cache_version:
        return None
    if payload.get("parser_signature") != pdf_parser_signature(spec.source_id):
        return None
    if payload.get("pdf_url") != spec.source_url:
        return None
    if payload.get("pdf_sha256") != _sha256_file(pdf_path):
        return None
    result_payload = payload.get("result")
    if not isinstance(result_payload, dict):
        return None
    result = PdfEnrichmentResult.from_dict(result_payload)
    if status is not None:
        status(
            f"Loaded cached {spec.display_name} descriptions for {len(result.descriptions)} mnemonic variants"
        )
    return result


def _save_cached_pdf_source(
    spec: PdfSourceSpec,
    pdf_path: Path,
    result: PdfEnrichmentResult,
    *,
    cache_path: Path | None = None,
) -> None:
    cache_path = cache_path or spec.cache_path
    ensure_dir(cache_path.parent)
    payload = {
        "cache_version": spec.cache_version,
        "parser_signature": pdf_parser_signature(spec.source_id),
        "pdf_url": spec.source_url,
        "pdf_sha256": _sha256_file(pdf_path),
        "result": result.to_dict(),
    }
    cache_path.write_bytes(msgpack.packb(payload, use_bin_type=True))


def load_or_parse_pdf_source(
    source_id: str,
    pdf_path: Path,
    *,
    cache_path: Path | None = None,
    status: Callable[[str], None] | None = None,
) -> PdfEnrichmentResult:
    spec = get_pdf_source(source_id)
    cached = _load_cached_pdf_source(spec, pdf_path, cache_path=cache_path, status=status)
    if cached is not None:
        return cached
    result = spec.parser(pdf_path, status=status)
    _save_cached_pdf_source(spec, pdf_path, result, cache_path=cache_path)
    if status is not None:
        status(
            f"Cached {spec.display_name} descriptions for {len(result.descriptions)} mnemonic variants"
        )
    return result


def find_pdf_source_path(source_id: str) -> Path | None:
    spec = get_pdf_source(source_id)
    return spec.find_source()


def _entry_names(record: InstructionRecord) -> list[str]:
    """Names of the manual entry of a record, the most specific one first."""
    name = record.mnemonic.upper()
    for prefix in ("REX64 ", "LOCK ", "REPE ", "REPNE "):
        name = name.removeprefix(prefix)
    name = name.removesuffix(" FAR")
    if name.startswith("RETF"):
        name = "RET"  # One entry for the near and the far return.
    operands = record.form.partition("(")[2].rstrip(")").split(", ")
    names = [f"{name} {operand}" for operand in operands] + [name]
    # uops.info marks the operand size: PUSHFW, SYSRETQ.
    return names + [name[:-1]] if name.endswith(("W", "Q")) else names


def merge_pdf_enrichment(
    instructions: list[InstructionRecord],
    source_id: str,
    result: PdfEnrichmentResult,
) -> list[tuple[InstructionRecord, PdfDescriptionPayload]]:
    """Add the manual text to the records. Returns each record with its entry."""
    merged = []
    for record in instructions:
        # The Intel SDM holds x86 mnemonics only; arm reuses names like ADC.
        if source_id == "intel-sdm" and record.architecture != "x86":
            continue
        # The manual has no XOP, and its VPSHLD is another instruction.
        if source_id == "intel-sdm" and "XOP" in record.isa:
            continue
        payload = next(filter(None, map(result.descriptions.get, _entry_names(record))), None)
        if payload is None:
            continue
        merged.append((record, payload))
        record.description = dict(payload.sections)
        pdf_ref = {
            "source_id": source_id,
            "label": get_pdf_source(source_id).display_name,
            "url": f"{payload.source_url}#page={payload.page_start}"
            if payload.page_start
            else payload.source_url,
            "page_start": str(payload.page_start or ""),
            "page_end": str(payload.page_end or ""),
        }
        record.pdf_refs = normalize_pdf_refs([*record.pdf_refs, pdf_ref], record.metadata)
        record.metadata = apply_legacy_pdf_metadata(dict(record.metadata), record.pdf_refs)
    return merged
