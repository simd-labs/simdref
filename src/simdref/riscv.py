"""RISC-V RVV instruction/intrinsic parsing and normalization."""

from __future__ import annotations

import html
import json
from typing import Any

from simdref.catkey import normalize_isa as _normalize_isa
from simdref.models import InstructionRecord, IntrinsicRecord

RISCV_RVV_INTRINSICS_PROJECT_URL = "https://github.com/riscv-non-isa/riscv-rvv-intrinsic-doc"


# The unified-db bundle writes this when the upstream YAML has no text.
_NO_SYNOPSIS = "No synopsis available."


def _string(value: Any) -> str:
    return str(value or "").strip()


def _string_map(value: Any) -> dict[str, str]:
    if not isinstance(value, dict):
        return {}
    return {
        str(key).strip(): str(item).strip()
        for key, item in value.items()
        if str(key).strip() and str(item).strip()
    }


def _string_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    return []


def _adoc_cells(line: str, separator: str) -> str:
    """One AsciiDoc table row with ``|`` between the cells and no cell format."""
    cells = line.split(separator)
    for i, cell in enumerate(cells[:-1]):
        head, _, spec = cell.rpartition(" ")
        if spec == "h" or (set(spec) & set("+^<>") and set(spec) <= set(".+^<>h0123456789")):
            cells[i] = head
    return "|".join(cells)


def _adoc_text(text: str) -> str:
    """The AsciiDoc of the unified-db as plain text.

    A template condition stays in the text as ``[if X: ... ]``: it says when the text applies.
    """
    lines: list[str] = []
    separator = ""
    note = ""
    for raw in text.replace(" +\n", " ").splitlines():
        line = raw.strip()
        if line in ("|===", "!==="):
            separator = "" if separator else line[0]
        elif line in ("--", "---", "----", "===="):
            pass
        elif line in ("[NOTE]", "[Note]", "[TIP]"):
            note = "Note: "
        elif (line[:1] == "[" and line[-1:] == "]") or line[:3] == "(((":
            pass
        elif note and line:
            lines.append(note + line)
            note = ""
        elif separator:
            lines.append(_adoc_cells(raw, separator))
        elif line[:1] == "." and line[1:2].isupper():
            lines.append(line[1:])
        else:
            lines.append(raw)
    text = "\n".join(lines)
    for old, new in (
        ("[.rotate]#", ""),
        ("`#", "`"),
        ("latexmath:[$-\\infty$]", "-\u221e"),
        ("latexmath:[$+\\infty$]", "+\u221e"),
        ("latexmath:[$\\infty$]", "\u221e"),
        ("latexmath:[$-0$]", "-0"),
        ("latexmath:[$+0$]", "+0"),
        ("^128^", "^128"),
        ("^7^", "^7"),
        ("^2^", "^2"),
        ("\\(R)", "(R)"),
        ("{%-", "{%"),
        ("-%}", "%}"),
        ("{% if ", "[if "),
        ("{% else %}", "][else:"),
        ("{% endif %}", "]"),
        (" %}\n", ":\n"),
        (" %}", ": "),
    ):
        text = text.replace(old, new)
    return text


def _normalize_sections(item: dict[str, Any]) -> dict[str, str]:
    sections: dict[str, str] = {}
    for key in ("description", "doc_sections", "sections", "descriptions"):
        value = item.get(key)
        if isinstance(value, dict):
            sections.update(_string_map(value))
    if not sections:
        description = _string(item.get("description_text") or item.get("description"))
        if description:
            sections["Description"] = description
        operation = _string(
            item.get("operation") or item.get("operation_text") or item.get("pseudocode")
        )
        if operation:
            sections["Operation"] = operation
    if "Description" in sections:
        sections["Description"] = _adoc_text(html.unescape(sections["Description"]))
    return sections


def _normalize_policy(value: Any) -> str:
    normalized = _string(value).casefold().replace("-", "").replace("_", "")
    aliases = {
        "": "agnostic",
        "ta": "agnostic",
        "ma": "agnostic",
        "tama": "agnostic",
        "tum": "tum",
        "tu": "tu",
        "mu": "mu",
        "tumu": "tumu",
    }
    return aliases.get(normalized, normalized)


def _normalize_masking(value: Any) -> str:
    normalized = _string(value).casefold().replace("-", "").replace("_", "")
    if normalized in {"", "nomask", "unmasked", "false"}:
        return "unmasked"
    if normalized in {"mask", "masked", "true"}:
        return "masked"
    return normalized


def _tail_policy(policy: str) -> str:
    if "tu" in policy:
        return "undisturbed"
    return "agnostic"


def _mask_policy(policy: str, masking: str) -> str:
    if masking != "masked":
        return ""
    if "mu" in policy:
        return "undisturbed"
    return "agnostic"


def _instruction_form(item: dict[str, Any], mnemonic: str) -> str:
    explicit = _string(item.get("form"))
    if explicit:
        return explicit
    policy = _normalize_policy(item.get("policy") or item.get("tail_policy"))
    masking = _normalize_masking(item.get("masking"))
    suffix: list[str] = []
    if masking and masking != "unmasked":
        suffix.append(masking)
    if policy and policy not in {"agnostic", "default"}:
        suffix.append(policy)
    if suffix:
        return f"{mnemonic} [{' '.join(suffix)}]"
    return mnemonic


def _rv_encoding_rows(value: Any) -> list[list]:
    """Normalize the vendor-computed ``[base, bits, mask, match]`` rows."""
    rows: list[list] = []
    if not isinstance(value, list):
        return rows
    for row in value:
        if not isinstance(row, (list, tuple)) or len(row) != 4:
            continue
        base, bits, mask, match = row
        try:
            rows.append([str(base), int(bits), int(mask), int(match)])
        except (TypeError, ValueError):
            continue
    return rows


def parse_riscv_instruction_payload(text: str) -> list[InstructionRecord]:
    payload = json.loads(text)
    if isinstance(payload, dict) and payload.get("format") == "riscv-unified-db-v1":
        candidates = payload.get("instructions") or []
    elif isinstance(payload, list):
        candidates = payload
    else:
        candidates = payload.get("instructions") or payload.get("records") or []

    records: list[InstructionRecord] = []
    for item in candidates:
        if not isinstance(item, dict):
            continue
        mnemonic = _string(
            item.get("mnemonic")
            or item.get("name")
            or item.get("instruction")
            or item.get("syntax")
            or item.get("asm")
        ).casefold()
        if not mnemonic:
            continue
        metadata = _string_map(item.get("metadata"))
        url = _string(item.get("url") or item.get("reference_url") or item.get("reference"))
        if url:
            metadata["url"] = url
        policy = _normalize_policy(
            item.get("policy")
            or item.get("tail_policy")
            or metadata.get("policy")
            or metadata.get("tail_policy")
            or "agnostic"
        )
        masking = _normalize_masking(item.get("masking") or metadata.get("masking") or "unmasked")
        metadata.setdefault("policy", policy)
        metadata.setdefault("masking", masking)
        metadata.setdefault("tail_policy", _tail_policy(policy))
        mask_policy = _string(
            item.get("mask_policy") or metadata.get("mask_policy") or _mask_policy(policy, masking)
        )
        if mask_policy:
            metadata.setdefault("mask_policy", mask_policy)
        if item.get("extension"):
            metadata.setdefault("extension", _string(item.get("extension")))
        description = _normalize_sections(item)
        summary_text = _string(
            item.get("summary") or item.get("brief") or item.get("description_text")
        )
        if summary_text == _NO_SYNOPSIS:
            summary_text = ""
        record = InstructionRecord(
            mnemonic=mnemonic,
            form=_instruction_form(item, mnemonic),
            summary=f"{summary_text.rstrip('.')}." if summary_text else "",
            architecture="riscv",
            isa=_normalize_isa(
                item.get("isa")
                or item.get("extensions")
                or item.get("extension")
                or metadata.get("extensions")
                or ["V"]
            ),
            operand_details=[
                {key: str(value).strip() for key, value in operand.items() if str(value).strip()}
                for operand in (item.get("operand_details") or [])
                if isinstance(operand, dict)
            ],
            metadata=metadata,
            aliases=_string_list(item.get("aliases")),
            description=description,
            source="riscv-unified-db",
        )
        # RVV masked/unmasked variants share one encoding (spec K3): the key
        # lives on the base-instruction row only. The vendor tool computes the
        # [base, bits, mask, match] rows from the instruction YAML.
        if record.form == record.mnemonic:
            patterns = _rv_encoding_rows(item.get("encoding"))
            if patterns:
                record.enc_bits = patterns[0][1]
                record.enc_mask = patterns[0][2]
                record.enc_match = patterns[0][3]
                record.enc_extra = patterns
        records.append(record)
    return records


def _infer_intrinsic_policy(name: str) -> tuple[str, str]:
    lowered = name.casefold()
    policy = "agnostic"
    masking = "masked" if lowered.endswith(("_m", "_mu", "_tum", "_tumu")) else "unmasked"
    for suffix in ("_tumu", "_tum", "_mu", "_tu"):
        if lowered.endswith(suffix):
            policy = suffix.removeprefix("_")
            break
    return policy, masking


def _normalize_instruction_ref(raw_ref: dict[str, Any], intrinsic_name: str) -> dict[str, str]:
    ref_name = _string(raw_ref.get("name") or raw_ref.get("mnemonic") or raw_ref.get("instruction"))
    form = _string(raw_ref.get("form") or raw_ref.get("syntax") or ref_name)
    inferred_policy, inferred_masking = _infer_intrinsic_policy(intrinsic_name)
    policy = _normalize_policy(
        raw_ref.get("policy") or raw_ref.get("tail_policy") or inferred_policy
    )
    masking = _normalize_masking(raw_ref.get("masking") or inferred_masking)
    ref = {
        "architecture": "riscv",
        "name": ref_name,
        "form": form or ref_name,
        "isa": _string(raw_ref.get("isa") or raw_ref.get("extension")),
        "policy": policy,
        "masking": masking,
        "tail_policy": _string(raw_ref.get("tail_policy") or _tail_policy(policy)),
        "mask_policy": _string(raw_ref.get("mask_policy") or _mask_policy(policy, masking)),
    }
    return {key: value for key, value in ref.items() if value}


def parse_riscv_intrinsics_payload(text: str) -> list[IntrinsicRecord]:
    payload = json.loads(text)
    if isinstance(payload, dict) and payload.get("format") == "riscv-rvv-intrinsics-v1":
        candidates = payload.get("intrinsics") or []
    elif isinstance(payload, list):
        candidates = payload
    else:
        candidates = payload.get("intrinsics") or payload.get("records") or []

    records: list[IntrinsicRecord] = []
    for item in candidates:
        if not isinstance(item, dict):
            continue
        name = _string(item.get("name"))
        if not name:
            continue
        refs: list[dict[str, str]] = []
        rendered_instructions: list[str] = []
        for raw_ref in item.get("instruction_refs") or []:
            if not isinstance(raw_ref, dict):
                continue
            ref = _normalize_instruction_ref(raw_ref, name)
            if not ref["name"]:
                continue
            if not ref["form"]:
                ref["form"] = ref["name"]
            rendered_instructions.append(ref["form"])
            refs.append(ref)
        if not refs:
            for raw_instruction in item.get("instructions") or []:
                ref = _normalize_instruction_ref(
                    {"name": raw_instruction, "form": raw_instruction}, name
                )
                if ref["name"]:
                    rendered_instructions.append(ref["form"])
                    refs.append(ref)
        inferred_policy, inferred_masking = _infer_intrinsic_policy(name)
        metadata = _string_map(item.get("metadata"))
        metadata.setdefault("policy", inferred_policy)
        metadata.setdefault("masking", inferred_masking)
        metadata.setdefault("tail_policy", _tail_policy(inferred_policy))
        mask_policy = _mask_policy(inferred_policy, inferred_masking)
        if mask_policy:
            metadata.setdefault("mask_policy", mask_policy)
        records.append(
            IntrinsicRecord(
                name=name,
                signature=_string(item.get("signature") or name),
                description=_string(item.get("description")),
                header=_string(item.get("header") or "riscv_vector.h"),
                url=_string(
                    item.get("url") or item.get("reference_url") or RISCV_RVV_INTRINSICS_PROJECT_URL
                ),
                architecture="riscv",
                isa=_normalize_isa(item.get("isa") or ["V"]),
                category=_string(item.get("category") or "RVV"),
                subcategory=_string(item.get("subcategory")),
                instructions=rendered_instructions,
                instruction_refs=refs,
                metadata=metadata,
                doc_sections=_string_map(item.get("doc_sections") or item.get("sections")),
                notes=_string_list(item.get("notes")),
                aliases=_string_list(item.get("aliases")),
                source="rvv-intrinsic-doc",
            )
        )
    return records
