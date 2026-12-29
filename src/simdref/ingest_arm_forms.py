"""Match an ACLE instruction reference to the catalog forms of its mnemonic.

ACLE writes "LD1 {Vt.4S},[Xn]", the catalog "LD1 ({<OPT_SPACE>V0.4S<OPT_SPACE>},
[<XNSP_OPTION>])". Both sides reduce to one shape for each operand. A field
that a side leaves open is empty and agrees with every value.
"""

from __future__ import annotations

from functools import lru_cache

from simdref.asmline import split_operands
from simdref.catkey import operands_of_key
from simdref.models import InstructionRecord

# kind, elements, lanes, register counts, detail (index, predicate mode, ZA part, address mode)
Shape = tuple[str, str, str, str, str]
_KINDS = (
    ("ZT0", "ZT"),
    ("ZA", "ZA"),
    ("Z", "Z"),
    ("PN", "PN"),
    ("PRF", ""),
    ("PST", ""),
    ("P", "P"),
    ("VL>", ""),
    ("V", "V"),
    ("M_RM", "V"),
    ("X", "R"),
    ("W", "R"),
    ("R", "R"),
    ("#", "#"),
    ("IMM", "#"),
    # "Dd.D[0]" of ACLE is a vector element; the scalar names return before.
    ("D", "V"),
)
_SCALAR_ANY = ("V>", "V_", "VA_", "VB_")
_GENERAL_REGISTERS = {"int32_t": "W", "uint32_t": "W", "int64_t": "X", "uint64_t": "X"}
_FLOAT_TYPES = ("float16_t ", "float32_t ", "float64_t ", "bfloat16_t ", "mfloat8_t ")


def _register_number(name: str) -> int:
    """2 for "ZREG2" and "<ZN2__3>", 1 for "VT", 4 for "VN+3"."""
    head, plus, offset = name.partition("+")
    digits = "".join(char for char in head.partition("__")[0] if char.isdecimal())
    return int(offset) + 1 if plus else int(digits or 1)


def _list_shape(text: str) -> Shape:
    if text in ("{ZA}", "{MASK}"):  # ZERO: the tile mask is an immediate
        return ("#", "", "", "", "")
    inner, _, index = text[1:].rpartition("}")
    items = split_operands(inner)
    first, dash, last = items[0].partition("-")
    kind, elements, lanes, _, detail = _shape(first.strip())
    counts = str(len(items))
    if dash and "ZREG" in first:
        # ACLE writes two registers with a comma and "Zreg1 - Zreg2" for three or four.
        counts = "34"
    elif dash:
        ends = [_register_number(name.partition(".")[0]) for name in (first, last)]
        counts = str(ends[1] - ends[0] + 1)
    return (kind, elements, lanes, counts, "[" if index else detail)


def _address_shape(text: str) -> Shape:
    inner, _, pre_index = text[1:].partition("]")
    base, *rest = [part.strip() for part in inner.split(",")]
    base, optional, _ = base.partition("<OPTIONAL_")
    kind, elements, *_ = _shape(base.partition("#")[0])
    if optional or (rest and "#" in rest[0] and rest[0][0] != "#"):
        mode = ""  # an optional offset register, or the open shift of ADR
    elif not rest or rest[0].startswith("#"):
        mode = "imm" + pre_index
    else:
        offset_kind, offset_elements, *_ = _shape(rest[0])
        extend = rest[1] if len(rest) > 1 else ""
        shift = "LSL" if extend.startswith("LSL") else "XTW" if extend else ""
        scaled = "#" if "#" in extend else ""
        mode = f"{offset_kind}{offset_elements if offset_kind == 'Z' else ''} {shift}{scaled}"
    return ("[" + kind, elements if kind == "Z" else "", "", "", mode)


def _za_detail(text: str) -> str:
    """The part of ZA (tile, slice or array), an offset range and the vector group."""
    name, bracket, offset = text.partition("[")
    if not bracket:
        return "tile"
    part = "slice" if "<HV" in name or name.partition(".")[0].endswith(("H", "V")) else "array"
    group = "x2" if "VGX2" in offset else "x4" if "VGX4" in offset else ""
    return f"{part}{':' if ':' in offset else ''}{group}"


def _shape(text: str) -> Shape:
    if text.startswith("["):
        return _address_shape(text)
    if text.startswith("{"):
        return _list_shape(text)
    name, dot, arrangement = text.partition(".")
    bare = name.lstrip("<")
    if not dot and bare.startswith(_SCALAR_ANY):
        return ("F", "", "", "1", "")
    if not dot and bare[:1] in ("B", "H", "S", "D", "Q"):
        return ("F", bare[0], "", "1", "")
    kind = next((kind for prefix, kind in _KINDS if bare.startswith(prefix)), "")
    if kind in ("", "#"):
        return (kind, "", "", "", "")
    if kind == "R":
        return (kind, bare[0] if bare[0] in "XW" and "WORX" not in bare else "", "", "1", "")
    if kind == "Z" and "<WV" in text:
        kind = "ZA"
    if arrangement.startswith("<T_"):  # "<T_SD>", "<T_XT_HSD>"
        arrangement = arrangement.partition(">")[0].rpartition("_")[2]
    arrangement = arrangement.partition("[")[0].partition("/")[0].partition("<")[0]
    elements = arrangement.lstrip("0123456789")
    lanes = arrangement[: len(arrangement) - len(elements)]
    if not elements or elements.strip("BHSDQ"):
        elements = lanes = ""
    if kind == "ZA":
        detail = _za_detail(text)
    elif kind in ("P", "PN"):
        mode = text.partition("/")[2]
        detail = mode if mode in ("M", "Z") else ""
    else:
        detail = "[" if "[" in text else "" if "#" in text else "-"
    return (kind, elements, lanes, "1", detail)


@lru_cache(maxsize=None)
def _row_shapes(key: str, half: bool) -> tuple[Shape, ...]:
    # "4S" stands for every arrangement of the row.
    text = key.upper().replace("<OPT_SPACE>", "").replace("<HASH>", "#").replace(".4S", "")
    shapes = [_shape(operand) for operand in operands_of_key(text)]
    # The open elements of an fp16 group are H, those of a shift or a compare
    # by a wide .D vector are narrower than D.
    wide = any(kind == "Z" and elements == "D" for kind, elements, *_ in shapes)
    closed = {"V": "H", "F": "H"} if half else {"Z": "BHS"} if wide else {}
    return tuple(
        (kind, elements or closed.get(kind, ""), *rest) for kind, elements, *rest in shapes
    )


def _reference_shapes(form: str, signature: str) -> list[Shape]:
    """The shapes of an ACLE operand list; the optional pattern operands drop."""
    operands = split_operands(form.partition("//")[0].replace("(scalar)", "").strip().upper())
    arguments = signature.partition("(")[2].split(", ")
    if any(argument.startswith(_FLOAT_TYPES) for argument in arguments):
        # vdup_n_f32 has "rn" too, but its float argument is element 0 of a vector register.
        operands = ["VN[0]" if operand in ("RN", "XN") else operand for operand in operands]
    if operands[0] == "VD.1D" and "[" in operands[1]:
        operands[0] = "DD"  # the vector DUP has no 1D: vget_high_s64 is the scalar DUP
    return [
        _shape(operand)
        for operand in operands
        if operand not in ("ALL", "PATTERN") and not operand.startswith(("MUL ", "VL"))
    ]


def _with_general_register(wanted: list[Shape], signature: str) -> list[Shape]:
    """The operands of a scalar conversion with its C integer in W or X.

    ACLE lists "FCVTZS Sd,Sn" for vcvts_s32_f32, the compilers use "fcvtzs w0, s0".
    """
    result, _, rest = signature.partition(" ")
    types = (result, rest.partition("(")[2].partition(" ")[0])
    return [
        ("R", _GENERAL_REGISTERS[name], "", "1", "") if name in _GENERAL_REGISTERS else shape
        for name, shape in zip(types, wanted)
    ]


def _agree(ours: Shape, theirs: Shape) -> bool:
    kinds, elements, lanes, counts, details = zip(ours, theirs)
    return all(a in b or b in a for a, b in (elements, counts)) and all(
        not a or not b or a == b for a, b in (kinds, lanes, details)
    )


def _best_rows(rows: list[InstructionRecord], wanted: list[Shape]) -> list[InstructionRecord]:
    """The *rows* that agree with *wanted*.

    One assembly line has one encoding, so a row that fixes more of the shape
    wins over a row that leaves it open. The exception is a strided register
    list, which ACLE does not name: it stays beside the consecutive list.
    """
    scored: list[tuple[int, bool, InstructionRecord]] = []
    for row in rows:
        # The size bits of the fp16 groups are fixed: each element is H.
        shapes = _row_shapes(row.key, row.metadata.get("group", "").endswith("fp16"))
        if len(shapes) == len(wanted) and all(map(_agree, wanted, shapes)):
            known = sum(bool(a and b) for pair in zip(wanted, shapes) for a, b in zip(*pair))
            scored.append((known, "-<" in row.key, row))
    best = {consecutive: known for known, consecutive, _ in sorted(scored, key=lambda s: s[0])}
    return [row for known, consecutive, row in scored if known == best[consecutive]]


def matching_forms(
    rows: list[InstructionRecord], form: str, signature: str
) -> list[InstructionRecord]:
    """The *rows* whose operands agree with the ACLE operands *form* of the C *signature*.

    No agreement gives an empty list.
    """
    wanted = _reference_shapes(form, signature)
    matched = _best_rows(rows, wanted)
    if len(wanted) == 2 and any("CVT" in row.mnemonic for row in rows):
        general = _with_general_register(wanted, signature)
        matched += _best_rows(rows, general) if general != wanted else []
    return matched
