"""Doc comments of the Clang x86 headers, for text that the other sources lack."""

from __future__ import annotations

from dataclasses import dataclass

from simdref.models import InstructionRecord, IntrinsicRecord

_WIDTHS = (("_mm512_", "ZMM"), ("_mm256_", "YMM"), ("_mm_", "XMM"))


@dataclass(slots=True)
class ClangDoc:
    name: str
    header: str
    line: int
    instructions: list[str]
    text: str
    operation: str
    int_parameter: bool


def _plain(line: str) -> str:
    for mark in ("\\c ", "\\a ", "<c> ", " </c>", "<c>", "</c>"):
        line = line.replace(mark, "")
    return line


def _function_name(code: str) -> str:
    """The first word before a "(" that is not an attribute."""
    for chunk in code.split("(")[:-1]:
        words = chunk.split()
        if words and words[-1].startswith("_"):
            if not words[-1].startswith(("__attribute", "__target", "__DEFAULT", "__min_")):
                return words[-1]
    return ""


def _named_instructions(comment: str) -> list[str]:
    """Names in "This intrinsic corresponds to the <c> X / Y </c> instruction"."""
    _, found, tail = comment.partition("corresponds to ")
    names, ended, _ = tail.partition("instruction")
    if not (found and ended):
        return []
    words = _plain(names).replace("/", " ").replace(",", " ").split()
    return [w for w in words if len(w) > 2 and w.isalnum() and w.isupper()]


def _sections(comment: list[str]) -> tuple[str, str]:
    """The prose and the ``\\code{.operation}`` block of one comment."""
    paragraphs: list[list[str]] = [[]]
    operation: list[str] = []
    code: list[str] | None = None
    for line in comment:
        word = line.strip()
        if word.startswith("\\code"):
            code = operation if word == "\\code{.operation}" else []
        elif word == "\\endcode":
            code = None
        elif code is not None:
            code.append(line)
        elif not word:
            paragraphs.append([])
        elif word.startswith("\\headerfile"):
            continue
        elif word.startswith(("\\param", "\\return")):
            command, _, rest = word.partition(" ")
            label = "Returns" if command.startswith("\\return") else rest.strip() + ":"
            paragraphs.append([label])
        else:
            paragraphs[-1].append(word)
    prose = [_plain(" ".join(p)) for p in paragraphs if p]
    return (
        "\n".join(p for p in prose if not p.startswith("This intrinsic corresponds to")),
        "\n".join(operation).rstrip(),
    )


def parse_clang_header(header: str, source: str) -> list[ClangDoc]:
    docs: list[ClangDoc] = []
    lines = source.split("\n")
    comment: list[str] = []
    for number, line in enumerate(lines):
        if line.startswith("///"):
            comment.append(line[4:])
            continue
        if not comment:
            continue
        code = "\n".join(lines[number : number + 8]).split("{")[0]
        name = _function_name(code)
        instructions = _named_instructions(" ".join(comment))
        text, operation = _sections(comment)
        if name and (instructions or operation):
            parameters = code.partition(name)[2]
            docs.append(
                ClangDoc(
                    name=name,
                    header=header,
                    line=number - len(comment) + 1,
                    instructions=instructions,
                    text=text,
                    operation=operation,
                    int_parameter="int " in parameters or line.startswith("#define"),
                )
            )
        comment = []
    if not docs:
        raise ValueError(f"zero doc comments from {header}")
    return docs


def _operands(form: str) -> list[str]:
    return form.partition("(")[2].rstrip(")").split(", ")


def _describes(doc: ClangDoc, record: InstructionRecord) -> bool:
    """The vector width, the masking and the integer size agree."""
    operands = _operands(record.form)
    width = next((w for _, w in _WIDTHS if w in operands), "")
    if (
        width
        and doc.name.startswith("_mm")
        and width != next((w for p, w in _WIDTHS if doc.name.startswith(p)), "")
    ):
        return False
    zeroing = record.form.split(" (")[0].endswith("_Z")
    if ("_maskz_" in doc.name) != zeroing:
        return False
    if ("_mask_" in doc.name) != ("K" in operands and not zeroing):
        return False
    general = next((o[1:] for o in operands if o in ("R32", "R64")), "")
    return not (general and doc.name.endswith(("32", "64")) and not doc.name.endswith(general))


def apply_clang_docs(instructions: list[InstructionRecord], docs: list[ClangDoc], url: str) -> int:
    """Give each x86 row without a description the text of its intrinsics."""
    by_name: dict[str, list[ClangDoc]] = {}
    for doc in docs:
        for name in doc.instructions:
            by_name.setdefault(name, []).append(doc)
    filled = 0
    for record in instructions:
        if record.architecture != "x86" or record.description:
            continue
        found = [d for d in by_name.get(record.mnemonic, []) if _describes(d, record)]
        # A rounding variant adds nothing to the plain intrinsic.
        found = [d for d in found if "_round" not in d.name] or found
        immediate = any(o.startswith("I") for o in _operands(record.form))
        found = [d for d in found if d.int_parameter == immediate] or found
        if not found:
            continue
        for doc in found:
            record.description[f"Intrinsic {doc.name}"] = (
                f"Clang documents the intrinsic {doc.name}, which names this instruction. "
                f"The text is about the intrinsic and its parameters.\n{doc.text}"
            )
            if doc.operation:
                record.description[f"Operation of {doc.name}"] = doc.operation
            record.pdf_refs.append(
                {
                    "source_id": "clang-headers",
                    "label": f"Clang header {doc.header}",
                    "url": f"{url}{doc.header}#L{doc.line}",
                }
            )
        # A summary built from the operand list says less than the comment does.
        if record.summary.endswith(" operands."):
            first = found[0].text.partition("\n")[0].partition(". ")[0]
            record.summary = f"{first.rstrip('.')}."
        filled += 1
    return filled


def apply_clang_operations(
    intrinsics: list[IntrinsicRecord], docs: list[ClangDoc], url: str
) -> int:
    """Give an x86 intrinsic without an operation the one of its Clang comment."""
    by_name = {doc.name: doc for doc in docs if doc.operation}
    filled = 0
    for record in intrinsics:
        doc = by_name.get(record.name)
        if doc is None or record.architecture != "x86" or "Operation" in record.doc_sections:
            continue
        record.doc_sections["Operation"] = doc.operation
        record.notes.append(
            "The Intrinsics Guide has no operation for this intrinsic. The Operation text "
            f"is from the Clang header {doc.header}: {url}{doc.header}#L{doc.line}"
        )
        filled += 1
    return filled
