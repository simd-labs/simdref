"""Description sections of the A64 instruction rows.

Encoding, operands and features come from AARCHMRS. The operation text comes
from the Sail model of Arm.
"""

from __future__ import annotations

from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path
from typing import Any

from simdref.ingest_sources import ARM_SAIL_COMMIT, LOCAL_ARM_SAIL_FILES


def walk_nodes(node: Any) -> Iterator[dict[str, Any]]:
    if isinstance(node, dict):
        yield node
        for value in node.values():
            yield from walk_nodes(value)
    elif isinstance(node, list):
        for value in node:
            yield from walk_nodes(value)


# ---------------------------------------------------------------------------
# Feature conditions
# ---------------------------------------------------------------------------


def _feature(node: dict[str, Any]) -> str:
    if node.get("_type") == "AST.Function" and node.get("name") == "IsFeatureImplemented":
        return str(node["arguments"][0]["value"])
    return ""


def holds(condition: Any, absent: tuple[str, ...]) -> bool:
    """Whether *condition* can be true without the features of the *absent* prefixes.

    A test of an encoding field counts as true.
    """
    if not isinstance(condition, dict):
        return True
    if name := _feature(condition):
        return not name.startswith(absent)
    if condition.get("_type") == "AST.BinaryOp" and condition["op"] in ("&&", "||"):
        parts = (holds(condition[side], absent) for side in ("left", "right"))
        return all(parts) if condition["op"] == "&&" else any(parts)
    return True


def _terms(condition: dict[str, Any]) -> Iterator[dict[str, Any]]:
    if condition.get("_type") == "AST.BinaryOp" and condition["op"] == "&&":
        yield from _terms(condition["left"])
        yield from _terms(condition["right"])
    else:
        yield condition


def _condition_text(node: dict[str, Any]) -> str:
    if name := _feature(node):
        return name
    kind = node.get("_type")
    if kind in ("AST.Identifier", "Values.Value"):
        return str(node["value"])
    if kind == "AST.Bool":
        return "true" if node["value"] else "false"
    if kind == "AST.Set":
        return "{" + ", ".join(map(_condition_text, node["values"])) + "}"
    if kind == "AST.UnaryOp":
        return f"not ({_condition_text(node['expr'])})"
    if kind != "AST.BinaryOp":
        raise ValueError(f"unknown AARCHMRS condition node: {kind}")
    op = {"&&": "and", "||": "or", "IN": "in"}.get(node["op"], node["op"])
    sides = []
    for side in (node["left"], node["right"]):
        text = _condition_text(side)
        if side.get("_type") == "AST.BinaryOp" and side["op"] in ("&&", "||"):
            text = f"({text})"
        sides.append(text)
    return f"{sides[0]} {op} {sides[1]}"


def feature_lines(conditions: list[Any]) -> str:
    """One line for each part of *conditions* that names a feature."""
    lines = [
        _condition_text(term)
        for condition in conditions
        if condition
        for term in _terms(condition)
        if any(_feature(node) for node in walk_nodes(term))
    ]
    return "\n".join(dict.fromkeys(lines))


# ---------------------------------------------------------------------------
# Encoding and operands
# ---------------------------------------------------------------------------


def encoding_text(encoding: dict[str, Any]) -> str:
    """The bit fields of an encodeset, from bit 31 down."""
    rows: list[tuple[int, int, str, str]] = []  # high bit, low bit, name, value
    for entry in sorted(encoding["values"], key=lambda e: -e["range"]["start"]):
        low = entry["range"]["start"]
        high = low + entry["range"]["width"] - 1
        name = entry.get("name") or ""
        value = entry["value"]["value"].strip("'")
        # Adjacent fixed bits without a field name are one row.
        if rows and not name and not rows[-1][2] and "x" not in value + rows[-1][3]:
            high, _, _, upper = rows.pop()
            value = upper + value
        rows.append((high, low, name, value))
    lines = []
    for high, low, name, value in rows:
        bits = str(high) if high == low else f"{high}:{low}"
        if set(value) == {"x"}:
            text = name
        else:
            text = f"{name} = {value}" if name else value
        lines.append(f"{bits:<7}{text}".rstrip())
    return "\n".join(lines)


def _choice_text(body: dict[str, Any] | None, rules: dict[str, Any]) -> str | None:
    """The manual text of one choice, "" for an omitted part, None when it has no one text."""
    parts = []
    for symbol in (body or {}).get("symbols") or []:
        if "value" in symbol:
            parts.append(symbol["value"])
            continue
        rule = rules[symbol["rule_id"]]
        text = rule.get("default") or rule.get("display")
        if text is None:
            if not rule.get("symbols"):
                return None
            text = _choice_text(rule["symbols"], rules)
        if text is None:
            return None
        parts.append(text)
    return "".join(parts).strip()


def operands_text(node: dict[str, Any], rules: dict[str, Any]) -> str:
    """Each operand symbol of *node* with its possible values and its encoding fields."""
    encoded = (node.get("_meta") or {}).get("encoded_in") or {}
    choices: dict[str, dict[str, None]] = {}
    pending = [node.get("assembly") or {}]
    seen: set[str] = set()
    while pending:
        for symbol in pending.pop().get("symbols") or []:
            if "rule_id" not in symbol or symbol["rule_id"] in seen:
                continue
            seen.add(symbol["rule_id"])
            rule = rules[symbol["rule_id"]]
            display = rule.get("display")
            if not display:
                bodies = rule.get("choices") or [rule.get("symbols")]
                pending += [body for body in bodies if body]
            elif rule.get("choices"):
                texts = [_choice_text(body, rules) for body in rule["choices"]]
                if None not in texts:
                    values = choices.setdefault(display, {})
                    values.update(dict.fromkeys(text or "omitted" for text in texts))
    lines = []
    for symbol, fields in encoded.items():
        label = symbol if symbol.startswith("<") else f"{{{symbol}}}"
        field = ":".join(part["value"] for part in fields)
        values = ", ".join(choices.get(symbol) or ())
        lines.append(f"{label}: {values + '. ' if values else ''}Encoded in {field}.")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Sail operation text
# ---------------------------------------------------------------------------

SAIL_OLDER_THAN = ("FEAT_SVE2p2", "FEAT_SME2p2", "FEAT_SSVE_FEXPA")

SAIL_HEADER = (
    "// Sail model of the Arm A-profile architecture, v9.4-A.\n"
    "// Copyright (c) 2023 Arm Limited and others. BSD 3-Clause Clear license.\n"
    f"// https://github.com/rems-project/sail-arm/tree/{ARM_SAIL_COMMIT}/arm-v9.4-a\n"
)


def _clause_bits(line: str) -> tuple[int, int] | None:
    """(mask, match) of one ``__DecodeA64`` clause head; the first bit is bit 31."""
    bits = line.partition("([")[2].partition("]")[0].split(", ")
    if len(bits) != 32:
        return None
    mask = match = 0
    for index, bit in enumerate(bits):
        if bit != "_":
            mask |= 1 << (31 - index)
            match |= (bit == "bitone") << (31 - index)
    return mask, match


def parse_sail(text: str) -> tuple[dict[str, str], dict[str, list[tuple[int, int]]]]:
    """The functions of one Sail file by name, and the bit patterns of each decode function."""
    functions: dict[str, str] = {}
    patterns: dict[str, list[tuple[int, int]]] = {}
    body: list[str] = []
    name = ""
    clause: tuple[int, int] | None = None
    for line in text.splitlines():
        if line.startswith("function clause __DecodeA64"):
            clause = _clause_bits(line)
        elif line.startswith("function "):
            name = line.split()[1]
            clause = None
            body = [line]
        elif name:
            body.append(line)
            if line == "}":
                functions[name] = "\n".join(body)
                name = ""
        elif clause and line.lstrip().startswith("decode_"):
            patterns.setdefault(line.strip().partition("(")[0], []).append(clause)
    return functions, patterns


@lru_cache(maxsize=1)
def _sail(
    paths: tuple[Path, ...],
) -> tuple[dict[str, str], dict[str, list[tuple[int, int]]], dict[str, list[str]]]:
    """Functions, patterns, and decode functions by each prefix that can be an operation id."""
    functions: dict[str, str] = {}
    patterns: dict[str, list[tuple[int, int]]] = {}
    for path in paths:
        if not path.exists():
            continue
        found, bits = parse_sail(path.read_text(encoding="utf-8"))
        if not found or not bits:
            raise ValueError(f"no Sail decode functions in {path}")
        functions |= found
        patterns |= bits
    names: dict[str, list[str]] = {}
    for name in patterns:
        head = name.removeprefix("decode_").lower()
        if "_aarch64_" in head:
            names.setdefault(head.partition("_aarch64_")[0], []).append(name)
        else:
            parts = head.split("_")
            for end in range(2, len(parts)):
                names.setdefault("_".join(parts[:end]), []).append(name)
    return functions, patterns, names


def sail_operation(operation_id: str, mnemonic: str, mask: int, match: int) -> str:
    """The Sail execute and decode functions of one encoding, or ""."""
    functions, patterns, names = _sail(tuple(LOCAL_ARM_SAIL_FILES))
    key = operation_id.lower()
    # One XML page holds several compares: "fcmeq_p_p_z0" is also FCMGE.
    swapped = "_".join([mnemonic.lower(), *key.split("_")[1:]])
    for candidate in (key, swapped):
        found = [
            name
            for name in names.get(candidate, [])
            if name in functions and any((match ^ m) & mask & k == 0 for k, m in patterns[name])
        ]
        if found:
            break
    else:
        return ""
    blocks: dict[str, None] = {}
    for name in found:
        decode = functions[name]
        for word in decode.split():
            call = word.partition("(")[0]
            if call.startswith("execute_") and call in functions:
                blocks[functions[call]] = None
        blocks[decode] = None
    return SAIL_HEADER + "\n" + "\n\n".join(blocks)
