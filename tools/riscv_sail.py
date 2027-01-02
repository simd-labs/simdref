"""Per-instruction operation from the RISC-V Sail model (BSD-2-Clause).

The ``assembly`` clause of a constructor spells its mnemonics. The ``execute``
clause of the same constructor is the operation, and one clause often serves a
group. A ``match`` on the value that selects the mnemonic keeps that arm only.
"""

from __future__ import annotations

from itertools import product
from pathlib import Path

PROJECT_URL = "https://github.com/riscv/sail-riscv"
SOURCE_DIR = "model"

_OPEN, _CLOSE = "([{", ")]}"


def _code(text: str):
    """``(index, character)`` of each character outside comments and strings."""
    i, end = 0, len(text)
    while i < end:
        if text.startswith("//", i):
            i = text.find("\n", i)
            i = end if i < 0 else i
        elif text.startswith("/*", i):
            close = text.find("*/", i)
            i = end if close < 0 else close + 2
        elif text[i] == '"':
            close = i + 1
            while close < end and text[close] != '"':
                close += 2 if text[close] == "\\" else 1
            i = close + 1
        else:
            yield i, text[i]
            i += 1


def _split(text: str, separator: str) -> list[str]:
    """Split at *separator* outside brackets, comments and strings."""
    pieces, depth, start = [], 0, 0
    for i, char in _code(text):
        if char in _OPEN:
            depth += 1
        elif char in _CLOSE:
            depth -= 1
        elif char == separator and not depth:
            pieces.append(text[start:i])
            start = i + 1
    pieces.append(text[start:])
    return pieces


def _closing(text: str, opened: int) -> int:
    depth = 0
    for i, char in _code(text[opened:]):
        depth += (char in _OPEN) - (char in _CLOSE)
        if not depth:
            return opened + i
    raise SystemExit(f"unbalanced Sail text: {text[opened : opened + 80]!r}")


def _call(text: str) -> tuple[str, list[str]]:
    name, _, rest = text.strip().partition("(")
    inner = rest[: rest.rfind(")")]
    return name.strip(), [a.strip() for a in _split(inner, ",")] if inner.strip() else []


def _statements(source: str) -> list[tuple[int, str]]:
    """``(line number, text)`` of each top-level ``mapping`` and ``function``."""
    starts = []
    offset = 0
    for number, line in enumerate(source.splitlines(keepends=True), 1):
        if line.startswith(("mapping ", "function ", "union ", "val ", "enum ", "register ")):
            starts.append((offset, number))
        offset += len(line)
    ends = [start for start, _ in starts[1:]] + [len(source)]
    return [(number, source[start:end]) for (start, number), end in zip(starts, ends)]


def _string_pairs(entry: str) -> tuple[str, str] | None:
    """``K <-> "s"`` or ``"s" <-> K`` as ``(K, s)``."""
    left, arrow, right = entry.partition("<->")
    if not arrow:
        return None
    left, right = _uncommented(left).strip(), _uncommented(right).strip()
    if left.startswith('"'):
        left, right = right, left
    if right[:1] != '"' or right[-1:] != '"' or right.count('"') != 2:
        return None
    return left, right[1:-1]


def _uncommented(text: str) -> str:
    return "\n".join(line.partition("//")[0] for line in text.splitlines())


def _arms_of(body: str, param: str, key: str) -> str:
    """*body* with each ``match <param>`` reduced to the arm of *key*."""
    word = f"match {param} {{"
    start = 0
    while (start := body.find(word, start)) >= 0:
        opened = start + len(word) - 1
        close = _closing(body, opened)
        arms = [a for a in _split(body[opened + 1 : close], ",") if _uncommented(a).strip()]
        own = [a for a in arms if _uncommented(a).partition("=>")[0].strip() == key]
        if len(own) == 1:
            # A comment on the line of the previous comma belongs to the previous arm.
            first, _, rest = own[0].partition("\n")
            arm = rest if first.strip().startswith("//") or not first.strip() else own[0]
            indent = body[body.rfind("\n", 0, start) + 1 : start]
            indent = indent[: len(indent) - len(indent.lstrip())]
            reduced = f"{word}\n{arm.rstrip()}\n{indent}}}"
            body = body[:start] + reduced + body[close + 1 :]
        start += len(word)
    return body


class _Model:
    def __init__(self, root: Path):
        # name -> {key: string}; name -> {key: bits} for the encodings.
        self.strings: dict[str, dict[str, str]] = {}
        self.bits: dict[str, dict[str, str]] = {}
        self.assembly: list[tuple[str, list[str], list[str]]] = []
        self.encodings: dict[str, list[tuple[list[str], list[str]]]] = {}
        self.execute: dict[str, list[tuple[list[str], str, str, int]]] = {}
        self.helpers: dict[tuple[str, str], str] = {}
        files = sorted((root / SOURCE_DIR).rglob("*.sail"))
        for path in files:
            relative = path.relative_to(root).as_posix()
            for number, statement in _statements(path.read_text()):
                self._read(relative, number, statement)
        self.keys = {key for pairs in self.strings.values() for key in pairs}

    def _read(self, path: str, number: int, statement: str) -> None:
        words = statement.split(None, 3)
        if words[0] == "mapping" and words[1] == "clause":
            head, _, value = statement.partition("=")
            name = head.split()[2]
            if name == "assembly":
                left, _, right = value.partition("<->")
                ctor, args = _call(left)
                parts = []
                for part in _split(right.split("\n\n")[0], "^"):
                    part = part.strip()
                    if part.startswith(("spc()", "sep()")):
                        break
                    parts.append(part.split("\n")[0].strip())
                self.assembly.append((ctor, args, parts))
            elif name == "encdec":
                left, _, right = value.partition("<->")
                ctor, args = _call(left)
                pattern = _uncommented(right).split(" when ")[0].split("\nwhen ")[0]
                self.encodings.setdefault(ctor, []).append(
                    (args, [p.strip() for p in _split(pattern, "@")])
                )
            elif pair := _string_pairs(value):
                self.strings.setdefault(name, {})[pair[0]] = pair[1]
        elif words[0] == "mapping":
            name = words[1].rstrip(":")
            opened = statement.find("= {")
            if opened < 0:
                return
            opened += 2
            for entry in _split(statement[opened + 1 : _closing(statement, opened)], ","):
                if pair := _string_pairs(entry):
                    self.strings.setdefault(name, {})[pair[0]] = pair[1]
                else:
                    key, _, value = _uncommented(entry).partition("<->")
                    if value.strip().startswith("0b"):
                        self.bits.setdefault(name, {})[key.strip()] = value.strip()[2:]
        elif statement.startswith("function clause execute"):
            head = statement.removeprefix("function clause execute").strip()
            # Both ``execute CTOR(a) =`` and ``execute (CTOR(a)) =`` occur.
            wrapped = head.startswith("(")
            head = head[1:] if wrapped else head
            ctor, _, rest = head.partition("(")
            close = _closing("(" + rest, 0)
            params = [a.strip() for a in _split(rest[: close - 1], ",")]
            body_start = statement.find("=", statement.find(rest) + close) + 1
            brace = len(statement) - len(statement[body_start:].lstrip())
            end = (
                _closing(statement, brace) + 1
                if statement[brace] == "{"
                else body_start + len(statement[body_start:].split("\n\n")[0])
            )
            self.execute.setdefault(ctor.strip(), []).append(
                (params, statement[:end].rstrip(), path, number)
            )
        elif words[0] == "function":
            name = words[1].partition("(")[0]
            opened = statement.find("{")
            if name.startswith("process_") and opened >= 0:
                end = _closing(statement, statement.find("= {") + 2) + 1
                self.helpers[path, name] = statement[:end].rstrip()

    def mnemonics(self):
        """``(mnemonic, ctor, {argument position: key})`` of each assembly clause."""
        for ctor, args, parts in self.assembly:
            choices = []
            for part in parts:
                if part.startswith('"'):
                    choices.append([(part.strip('"'), {})])
                    continue
                name, inner = _call(part)
                if name not in self.strings:
                    break
                keys = ",".join(inner)
                choices.append(
                    [
                        (text, {args.index(keys): key} if keys in args else {})
                        for key, text in self.strings[name].items()
                    ]
                )
            else:
                for combination in product(*choices):
                    bound = {k: v for _, binding in combination for k, v in binding.items()}
                    yield "".join(text for text, _ in combination), ctor, bound

    def encoding(self, ctor: str, bound: dict[int, str]) -> list[str]:
        """The pattern of the clause whose literal arguments agree with *bound*."""
        for args, pattern in self.encodings.get(ctor, []):
            if all(args[k] == v or args[k] not in self.keys for k, v in bound.items()):
                return pattern
        return []

    def funct6(self, ctor: str, args_bound: dict[int, str]) -> str:
        """The first six bits of the encoding, or ``""`` when they are not fixed."""
        first = (self.encoding(ctor, args_bound) or [""])[0]
        if first.startswith("0b"):
            return first[2:] if len(first) >= 8 else ""
        name, inner = _call(first) if "(" in first else ("", [])
        if name not in self.bits:
            return ""
        values = [self.bits[name].get(key, "") for key in args_bound.values()]
        return next((v for v in values if len(v) == 6), "")


def sail_entries(sail_root: Path, commit: str, mnemonics: list[str]) -> dict[str, dict]:
    """``mnemonic -> {operation, clause, cut, funct6, url}`` from the Sail model."""
    model = _Model(sail_root)
    wanted = set(mnemonics)
    entries: dict[str, dict[str, str]] = {}
    for mnemonic, ctor, bound in model.mnemonics():
        if mnemonic not in wanted or ctor not in model.execute or mnemonic in entries:
            continue
        for params, clause, path, number in model.execute[ctor]:
            # A literal parameter selects one of several clauses of a constructor.
            if any(params[k] != v and params[k] in model.keys for k, v in bound.items()):
                continue
            operation = clause
            for position, key in bound.items():
                operation = _arms_of(operation, params[position], key)
            helpers = [
                text
                for (file, name), text in model.helpers.items()
                if file == path and f"{name}(" in operation
            ]
            entries[mnemonic] = {
                "cut": operation != clause,
                "operation": "\n\n".join([operation, *helpers]),
                "clause": ctor,
                "funct6": model.funct6(ctor, bound),
                "url": f"{PROJECT_URL}/blob/{commit}/{path}?plain=1#L{number}",
            }
            break
    if not entries:
        raise SystemExit(f"no Sail clause found in {sail_root / SOURCE_DIR}")
    return entries
