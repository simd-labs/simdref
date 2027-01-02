"""Feature conditions of the AARCHMRS nodes."""

from __future__ import annotations

from typing import Any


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
