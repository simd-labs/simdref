#!/usr/bin/env python3
"""Generate vendored RISC-V source bundles from official upstream clones.

Clones the upstream repos into a temporary directory that is removed on exit,
unless --udb-root or --rvv-root names an existing clone, then writes the bundles.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

import yaml

from riscv_isa_manual import PROJECT_URL as ISA_PROJECT_URL
from riscv_isa_manual import manual_entries, unemphasize
from riscv_sail import PROJECT_URL as SAIL_PROJECT_URL
from riscv_sail import sail_entries


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = REPO_ROOT / "vendor" / "riscv"
# Same pinned commit .github/workflows/ci.yml uses; override with RISCV_UDB_COMMIT.
DEFAULT_UDB_COMMIT = "4e8e4b3e1cdafcf9746b208adb23eb54630b5d08"
# Pinned like the unified-db; override with RISCV_ISA_MANUAL_COMMIT.
DEFAULT_ISA_MANUAL_COMMIT = "c0f2aa27ec4935460e7ad7c15995aded7caf9410"
DEFAULT_SAIL_COMMIT = "80e9be9c570787cd1bf60e77dedb26cadeb17387"
RVV_PROJECT_URL = "https://github.com/riscv-non-isa/riscv-rvv-intrinsic-doc"
RVV_SPEC_URL = f"{RVV_PROJECT_URL}/blob/main/doc/rvv-intrinsic-spec.adoc"
UDB_PROJECT_URL = "https://github.com/riscv/riscv-unified-db"
V_DOC_URL = "https://docs.riscv.org/reference/isa/unpriv/v-st-ext.html"
VECTOR_CRYPTO_DOC_URL = "https://docs.riscv.org/reference/isa/unpriv/vector-crypto.html"
BFLOAT16_DOC_URL = "https://docs.riscv.org/reference/isa/unpriv/bfloat16.html"
INTRINSIC_SIGNATURE_RE = re.compile(
    r"(?P<sig>[A-Za-z_][A-Za-z0-9_ *]*\s+(?P<name>__riscv_[A-Za-z0-9_]+)\s*\(.*?\);)",
    re.DOTALL,
)
POLICY_SUFFIXES = ("_tumu", "_tum", "_mu", "_tu")
# Whole mnemonics only: a letter prefix also caught sh1add, sha256*, sctrclr, vsetvli and vslide*.
LOAD_STORE_RE = re.compile(
    r"(?:lb|lh|lw|ld|lbu|lhu|lwu|sb|sh|sw|sd"
    r"|(?:lr|sc)\.[wdq]"
    r"|amo[a-z0-9]+\.[bhwdq]"
    r"|(?:flh|flw|fld|flq|fsh|fsw|fsd|fsq)"
    r"|(?:vl|vs)(?:m|[1248]r|[1248]re\d+|e\d+(?:ff)?|se\d+|(?:ux|ox)ei\d+"
    r"|sseg\d+e\d+|seg\d+e\d+(?:ff)?|(?:ux|ox)seg\d+ei\d+)\.v"
    r"|c\.(?:flwsp|fswsp|fldsp|fsdsp|flw|fsw|fld|fsd"
    r"|lbu|lhu|lwsp|ldsp|swsp|sdsp|lh|lw|ld|sb|sh|sw|sd)"
    r"|hlvx\.(?:hu|wu)|hlv\.(?:b|bu|h|hu|w|wu|d)|hsv\.(?:b|h|w|d)"
    r"|cbo\.(?:clean|flush|inval|zero)"
    r"|prefetch\.[irw]"
    r")(?:\.(?:aq|rl|aqrl))?$"
)
# Assembler pseudoinstructions ("V" chapter) that expand to one instruction.
# vmsge{u}.vx expands to vmslt{u}.vx and an inversion, so it has no entry.
PSEUDO_INSTRUCTIONS = {
    "vfabs.v": "vfsgnjx.vv",
    "vfneg.v": "vfsgnjn.vv",
    "vmclr.m": "vmxor.mm",
    "vmfge.vv": "vmfle.vv",
    "vmfgt.vv": "vmflt.vv",
    "vmmv.m": "vmand.mm",
    "vmnot.m": "vmnand.mm",
    "vmset.m": "vmxnor.mm",
    "vmsge.vv": "vmsle.vv",
    "vmsgeu.vv": "vmsleu.vv",
    "vmsgt.vv": "vmslt.vv",
    "vmsgtu.vv": "vmsltu.vv",
    "vncvt.x.x.w": "vnsrl.wx",
    "vneg.v": "vrsub.vx",
    "vabs.v": "vabd.vx",
    "vnot.v": "vxor.vi",
    "vwcvt.x.x.v": "vwadd.vx",
    "vwcvtu.x.x.v": "vwaddu.vx",
}
# Intrinsic names that differ from the mnemonic. The BF16 source selects the instruction.
INTRINSIC_NAMES = {
    "vfncvt.sat.f.f.w": "vfncvtbf16.sat.f.f.w",
    "vsetvl": "vsetvli",
    "vsetvlmax": "vsetvli",
}
# Pseudo intrinsics of the RVV intrinsic specification: the name part, then what each does.
PSEUDO_INTRINSICS = {
    "vreinterpret": "Reads the same register bits as another type. Makes no instruction.",
    "vundefined": "Returns an unspecified value, to initialize a variable or to pass to vset "
    "or vcreate. Makes no instruction.",
    "vget": "Returns the register group at a constant index of a larger group or tuple. No "
    "fixed instruction: the compiler emits zero or more.",
    "vset": "Returns the larger group or tuple with the register group at a constant index "
    "replaced. No fixed instruction: the compiler emits zero or more.",
    "vcreate": "Builds a larger group or tuple from the arguments, like one vset for each.",
    "vlmul_trunc": "Returns the register group at index 0 of a larger group, like vget.",
    "vlmul_ext": "Returns a larger register group that holds the source at index 0, like vset.",
    "vlenb": "Returns the vlenb CSR, the vector register length in bytes, with a csrr instruction.",
    "vsetvl": "Returns the vl for an AVL, at the element width and LMUL of the name. "
    "Usually vsetvli or vsetivli; the compiler can omit it.",
    "vsetvlmax": "Returns VLMAX for the element width and LMUL of the name. Usually vsetvli; "
    "the compiler can omit it.",
}
EXPANDED_PSEUDO = {
    "vmsge_vx": "vmsge.vx has no single instruction: the assembler expands it to vmslt.vx "
    "and mask operations.",
    "vmsgeu_vx": "vmsgeu.vx has no single instruction: the assembler expands it to vmsltu.vx "
    "and mask operations.",
}
POLICY_TEXT = {
    "": "No policy suffix: unmasked, tail agnostic.",
    "tu": "_tu: unmasked, tail undisturbed. The tail elements keep the values of vd.",
    "m": "_m: masked by vm, tail agnostic, mask agnostic.",
    "tum": "_tum: masked by vm, tail undisturbed, mask agnostic. "
    "The tail elements keep the values of vd.",
    "mu": "_mu: masked by vm, tail agnostic, mask undisturbed. "
    "The masked-off elements keep the values of vd.",
    "tumu": "_tumu: masked by vm, tail undisturbed, mask undisturbed. "
    "The tail and masked-off elements keep the values of vd.",
}


def git_rev(repo: Path) -> str:
    return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()


def ensure_git_repo(root: Path, url: str, ref: str | None = None) -> None:
    """Clone url into root. With a pinned ref, always fetch it and fail if HEAD differs.

    An unpinned clone that already exists in root is kept as is.
    """
    if ref is None and (root / ".git").exists():
        return
    try:
        if ref is None:
            subprocess.check_call(["git", "clone", "--depth", "1", url, str(root)])
        else:
            root.mkdir(parents=True, exist_ok=True)
            subprocess.check_call(["git", "-C", str(root), "init", "-q"])
            subprocess.check_call(["git", "-C", str(root), "fetch", "-q", "--depth", "1", url, ref])
            subprocess.check_call(["git", "-C", str(root), "checkout", "-q", "FETCH_HEAD"])
    except subprocess.CalledProcessError as exc:
        raise SystemExit(f"failed to clone {url} into {root}: {exc}")
    if ref is not None and (head := git_rev(root)) != ref:
        raise SystemExit(f"{root} is at {head}, not the pinned commit {ref}")


def _rv_bits_to_ints(bits: str) -> tuple[int, int, int]:
    mask = match = 0
    for char in bits:
        mask <<= 1
        match <<= 1
        if char == "1":
            mask |= 1
            match |= 1
        elif char == "0":
            mask |= 1
    return len(bits), mask, match


def _scalar_bits(item: object) -> str:
    if not isinstance(item, str):
        return ""
    probe = item[1:] if item.startswith('"') else item
    end = 0
    while end < len(probe) and probe[end] in "01xX-":
        end += 1
    return probe[:end]


def _match_bits(value: object) -> str:
    """First ``match:`` bit string in document order, the old regex shape."""
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "match":
                bits = _scalar_bits(item)
                if bits:
                    return bits
            bits = _match_bits(item)
            if bits:
                return bits
    elif isinstance(value, list):
        for item in value:
            bits = _match_bits(item)
            if bits:
                return bits
    return ""


def _encoding_rows(encoding: object) -> list[list]:
    """Compute [base, bits, mask, match] rows from the YAML encoding value.

    A flat ``match:`` applies to every base; a per-base block (RV32/RV64/...)
    yields one row per base named in the block.
    """
    rows: list[list] = []
    if isinstance(encoding, dict):
        for base, block in encoding.items():
            if base not in ("RV32", "RV64", "RV32E", "RV64E"):
                continue
            bits = _match_bits(block)
            if bits:
                rows.append([base, *_rv_bits_to_ints(bits)])
        if rows:
            return rows
        bits = _match_bits(encoding)
        if bits:
            rows.append(["", *_rv_bits_to_ints(bits)])
    return rows


def normalize_extension(extension: str) -> str:
    cleaned = extension.strip()
    if cleaned.casefold().startswith("zvl"):
        return "V"
    return cleaned or "V"


def sentence(text: str) -> str:
    cleaned = " ".join(part.strip() for part in text.splitlines() if part.strip())
    if not cleaned:
        return ""
    if "." in cleaned:
        return cleaned.split(".", 1)[0].strip() + "."
    return cleaned.rstrip(".") + "."


def instruction_category(mnemonic: str, isa: list[str]) -> str:
    lowered = mnemonic.casefold()
    isa_tokens = {token.casefold() for token in isa}
    if any(token.startswith("zvk") or token in {"zvbb", "zvbc"} for token in isa_tokens):
        return "Vector Crypto"
    if any(token.startswith("zvfbf") for token in isa_tokens):
        return "BFloat16"
    if LOAD_STORE_RE.fullmatch(lowered):
        return "Loads and Stores"
    if lowered.startswith("vm") and ".m" in lowered:
        return "Mask Operations"
    if "red" in lowered:
        return "Reductions"
    if lowered.startswith(("vrgather", "vslide", "vcompress", "vmv.")):
        return "Permute/Move"
    if lowered.startswith(("vw", "vn", "vzext", "vsext")):
        return "Widening/Narrowing"
    if lowered.startswith(("vf", "vmf")):
        return "Floating-Point"
    return "Arithmetic"


def instruction_doc_url(isa: list[str], source_url: str) -> str:
    lowered = {token.casefold() for token in isa}
    if any(token.startswith("zvfbf") for token in lowered):
        return BFLOAT16_DOC_URL
    if any(token.startswith("zvk") or token in {"zvbb", "zvbc"} for token in lowered):
        return VECTOR_CRYPTO_DOC_URL
    if "v" in lowered:
        return V_DOC_URL
    # Newer vector extensions (Zvabd, Zvdot4a8i, ...) have no docs.riscv.org page.
    return source_url


def _text(value: object) -> str:
    return str(value).strip() if isinstance(value, (str, int, float)) else ""


def _first_name(value: object) -> str:
    """First ``name:`` scalar in document order, the old definedBy scan."""
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "name":
                found = _text(item)
                if found:
                    return found
            found = _first_name(item)
            if found:
                return found
    elif isinstance(value, list):
        for item in value:
            found = _first_name(item)
            if found:
                return found
    return ""


# Vector text that contradicts the "V" chapter of the RISC-V ISA manual is replaced by rule.
WHOLE_RE = re.compile(r"v([ls])([1248])r(?:e(\d+))?\.v")
INDEXED_RE = re.compile(r"v([ls])([ou])x(?:seg(\d))?ei(\d+)\.v")
SEGMENT_RE = re.compile(r"v([ls])(s?)seg(\d)e(\d+)(ff)?\.v")
# The second source operand, named by the last letter of the mnemonic.
OPERAND = {"v": "vector register vs1", "x": "scalar register xs1", "i": "the unsigned immediate"}
FIXED_TEXT = {
    "vmv.v.v": ("", "Copies vector register group vs1 to vd. The instruction has no mask."),
    "vmv.v.x": (
        "",
        "Copies scalar register xs1 to all body elements of vd. The instruction has no mask.",
    ),
    "vfmv.v.f": (
        "Vector floating-point scalar splat.",
        "Copies floating-point register fs1 to all body elements of vd. "
        "The instruction has no mask.",
    ),
    "vfmv.s.f": (
        "Vector floating-point scalar to element 0 move.",
        "Copies floating-point register fs1 to element 0 of vd. The other elements "
        "follow the tail policy. The instruction has no mask.",
    ),
    "vfmv.f.s": (
        "",
        "Copies element 0 of vs2 to floating-point register fd. "
        "The instruction has no mask and ignores LMUL.",
    ),
    "vsetvli": (
        "Vector set vtype from an immediate and vl from a register.",
        "Sets vtype from the immediate, which holds SEW, LMUL and the tail and mask "
        "policies. Sets vl from the application vector length in xs1, and writes vl to "
        "xd. When xs1 is x0 and xd is not x0, vl becomes VLMAX. When both are x0, vl "
        "is kept.",
    ),
}


def _memory_text(mnemonic: str) -> tuple[str, str] | None:
    """(summary, description) of a whole-register, indexed or segment access.

    An empty summary keeps the upstream one.
    """
    if m := WHOLE_RE.fullmatch(mnemonic):
        op, count, eew = m.groups()
        load = op == "l"
        verb, reg = ("load", "vd") if load else ("store", "vs3")
        hint = f" EEW={eew} is a hint for the next use of the registers." if eew else ""
        return (
            f"Vector whole-register {verb} of {count} register{'s' if count != '1' else ''}"
            + (f", EEW={eew}." if eew else "."),
            f"{verb.title()}s {count} whole vector register{'s' if count != '1' else ''} "
            f"{'from memory at address xs1 into' if load else 'to memory at address xs1 from'} "
            f"{reg}. The transfer does not depend on vl or vtype. The instruction has no mask "
            f"and no stride.{hint}",
        )
    if m := INDEXED_RE.fullmatch(mnemonic):
        op, order, fields, eew = m.groups()
        load = op == "l"
        verb = "load" if load else "store"
        kind = "ordered" if order == "o" else "unordered"
        what = f"segments of {fields} SEW-bit fields" if fields else "SEW-bit elements"
        data = "vd" if load else "vs3"
        if fields:
            data = f"{fields} register groups at {data}"
        move = f"from memory into {data}" if load else f"from {data} to memory"
        return (
            f"Vector {kind} indexed {f'segment {verb}, {fields} fields,' if fields else verb} "
            f"with {eew}-bit indices.",
            f"{verb.title()}s {what} {move}, using vector mask vm. Each address is xs1 plus the "
            f"byte offset in the index register group vs2. The indices are {eew} bits wide and the "
            "data elements are SEW bits wide. "
            + ("Accesses are in element order." if order == "o" else "Accesses have no order."),
        )
    if m := SEGMENT_RE.fullmatch(mnemonic):
        op, strided, fields, eew, first_fault = m.groups()
        load = op == "l"
        stride = " with byte stride xs2" if strided else ""
        fault = (
            " Fault-only-first: a fault on segment 0 traps, and a later fault reduces vl."
            if first_fault
            else ""
        )
        return (
            "",
            f"{'Loads' if load else 'Stores'} segments of {fields} {eew}-bit fields "
            f"{'from' if load else 'to'} memory at address xs1{stride}, "
            f"{'into' if load else 'from'} {fields} register groups at {'vd' if load else 'vs3'}, "
            f"using vector mask vm. The field width is {eew} bits for each SEW.{fault}",
        )
    return None


def _arithmetic_text(mnemonic: str) -> tuple[str, str] | None:
    """(summary, description) of a fixed-point, shift, slide or extension instruction."""
    op, _, form = mnemonic.partition(".")
    operand = OPERAND.get(form[-1:], "")
    scalar = " with scalar" if form.endswith("x") else ""
    sign = "unsigned" if op.endswith("u") else "signed"
    if op in ("vssub", "vssubu"):
        return (
            f"Vector saturating {sign} subtract{scalar}.",
            f"Subtracts {operand} from vs2 with {sign} saturation and writes the results to vd, "
            "using vector mask vm. A result that overflows becomes the closest representable "
            "value and sets vxsat.",
        )
    if op == "vsmul":
        return (
            f"Vector signed saturating and rounding fractional multiply{scalar}.",
            f"Multiplies vs2 by {operand} as signed values, shifts the 2*SEW-bit product right "
            "by SEW-1 bits with vxrm rounding, and saturates the result into vd, using vector "
            "mask vm. Saturation sets vxsat.",
        )
    if op in ("vssrl", "vssra"):
        kind = "logical" if op == "vssrl" else "arithmetic"
        by = {"v": "vector", "x": "scalar", "i": "immediate"}[form[-1]]
        return (
            f"Vector scaling shift right {kind} by {by}.",
            f"Shifts each element of vs2 right by {operand}, {'zero' if op == 'vssrl' else 'sign'}"
            "-extending, rounds the shifted-out bits according to vxrm, and writes vd, using "
            "vector mask vm. Only the low lg2(SEW) bits of the shift amount are used.",
        )
    if op in ("vnclip", "vnclipu"):
        return (
            "",
            f"Shifts each 2*SEW-bit element of vs2 right by {operand}, rounds according to vxrm, "
            f"saturates to {'an' if sign == 'unsigned' else 'a'} {sign} SEW-bit value and writes vd, using vector mask vm. Only the "
            "low lg2(2*SEW) bits of the shift amount are used. Saturation sets vxsat.",
        )
    if op in ("vslideup", "vslidedown"):
        offset = OPERAND[form[-1]]
        effect = (
            "Element i of vs2 goes to element i+offset of vd, and elements below the offset "
            "do not change."
            if op == "vslideup"
            else "Element i of vd gets element i+offset of vs2, or 0 when i+offset is VLMAX or more."
        )
        return (
            "",
            f"Slides vs2 {op.removeprefix('vslide')} into vd by the offset in {offset}, "
            f"using vector mask vm. {effect}",
        )
    if op in ("vzext", "vsext"):
        factor = form.removeprefix("vf")
        return (
            "",
            f"{'Zero' if op == 'vzext' else 'Sign'}-extends SEW/{factor}-bit elements of vs2 to "
            "SEW-bit elements of vd, using vector mask vm.",
        )
    return None


def correct_vector_text(mnemonic: str, summary: str, description: str) -> tuple[str, str]:
    """Upstream summary and description, with the statements that are false replaced."""
    # A row with no synopsis stays as it is: no text is invented for it.
    if not mnemonic.startswith("v") or summary.startswith("No synopsis"):
        return summary, description
    if fixed := FIXED_TEXT.get(mnemonic) or _memory_text(mnemonic) or _arithmetic_text(mnemonic):
        return fixed[0] or summary, fixed[1]
    description = " ".join(description.split())
    if re.fullmatch(r"v(sse\d+|sm)\.v", mnemonic):
        description = description.replace("register vs2 ", "register vs3 ")
    if mnemonic == "vsub.vx":
        description = description.replace(
            "elements of vs2 from scalar xs1", "scalar xs1 from elements of vs2"
        )
    if mnemonic.startswith(("vw", "vfw")):
        description = description.replace("widens the results", "produces 2*SEW-bit results")
    if mnemonic.startswith("vms"):
        description = description.replace(
            "Supports vector masking and follows vector tail policy.",
            "Supports vector masking. The mask result is always tail-agnostic.",
        )
    return summary, description


def apply_manual(parsed: dict[str, object], entry: dict[str, str], sail: dict) -> None:
    """Take from the ISA manual and the Sail model what the unified-db lacks."""
    mnemonic = str(parsed["mnemonic"])
    vector = mnemonic.startswith("v")
    used: list[str] = []
    if not parsed["summary"] and entry.get("summary"):
        parsed["summary"] = entry["summary"].rstrip(".") + "."
        used.append("summary")
    corrected = FIXED_TEXT.get(mnemonic) or _memory_text(mnemonic) or _arithmetic_text(mnemonic)
    # A row with no unified-db synopsis has no corrected text yet.
    if corrected and not parsed["description"]:
        parsed["summary"] = corrected[0] or parsed["summary"]
        parsed["description"] = corrected[1]
    # Section prose covers a family, so a unified-db text of the instruction stays.
    if entry.get("description") and not parsed["description"]:
        parsed["description"] = entry["description"]
        used.append("description")
    syntax = entry.get("syntax", "")
    from_sail = ""
    # The unified-db code of a vsetvl instruction is complete. Its vector loops
    # ignore the mask, so a text of the manual or of Sail replaces them.
    if not parsed["operation"] or (vector and not mnemonic.startswith("vset")):
        # The code of an ``insn:`` section, then Sail, then a listing with a formula.
        if entry.get("operation") and not syntax:
            parsed["operation"] = entry["operation"]
            used.append("operation")
        elif sail:
            # An encoding that contradicts the unified-db means a wrong clause.
            for row in parsed["encoding"]:
                if vector and sail["funct6"] and int(sail["funct6"], 2) != row[3] >> 26:
                    raise SystemExit(f"{mnemonic}: Sail clause {sail['clause']} has another funct6")
            parsed["operation"] = sail["operation"]
            cut = " A match shows the arm of this instruction only." if sail["cut"] else ""
            from_sail = (
                f"Operation from the RISC-V Sail model, clause {sail['clause']} "
                f"(BSD-2-Clause).{cut}\n{sail['url']}"
            )
        elif entry.get("operation"):
            parsed["operation"] = entry["operation"]
            used.append("operation")
            syntax = ""
        elif syntax:
            parsed["operation"] = ""
    if syntax:
        parsed["syntax"] = syntax
        used.append("syntax")
    sources = []
    if used:
        parts = " and ".join([", ".join(used[:-1]), used[-1]]) if len(used) > 1 else used[0]
        # CC BY 4.0 asks for the credit, the licence and a note of the change of format.
        sources.append(
            f'{parts.capitalize()} from the RISC-V ISA manual, "{entry["title"]}" (CC BY 4.0), '
            f"as plain text.\n{entry['url']}"
        )
    if from_sail:
        sources.append(from_sail)
    parsed["source"] = "\n\n".join(sources)


def parse_instruction_file(path: Path, source_url: str) -> dict[str, object]:
    data = yaml.safe_load(path.read_text()) or {}
    if not isinstance(data, dict):
        return {}
    mnemonic = _text(data.get("name")).casefold()
    if not mnemonic:
        return {}
    text = _text(data.get("description"))
    # The AsciiDoc emphasis marks of the unified-db do not belong on a page.
    description = "\n".join(unemphasize(line) for line in text.split("\n"))
    operation = _text(data.get("operation()"))
    # The byte-identity lookup keys rows on the encoding (spec K3): the
    # [base, bits, mask, match] rows are computed here, at vendor time.
    encoding = _encoding_rows(data.get("encoding"))
    long_name = _text(data.get("long_name"))
    extension = normalize_extension(_first_name(data.get("definedBy")) or path.parent.name)
    # ``allOf`` needs each extension; any other rule keeps the first name.
    rule = (data.get("definedBy") or {}).get("extension") or {}
    required = [normalize_extension(c["name"]) for c in rule.get("allOf", []) if "name" in c]
    isa = required or [extension]
    summary, description = correct_vector_text(
        mnemonic, sentence(long_name or description or f"{mnemonic} instruction."), description
    )
    return {
        "mnemonic": mnemonic,
        "summary": summary,
        "description": description,
        "operation": operation,
        "isa": isa,
        "category": instruction_category(mnemonic, isa),
        "url": instruction_doc_url(isa, source_url),
        "extension": extension,
        "encoding": encoding,
    }


def iter_instruction_files(udb_root: Path) -> list[Path]:
    inst_root = udb_root / "spec" / "std" / "isa" / "inst"
    return sorted(inst_root.rglob("*.yaml"))


def infer_intrinsic_policy(name: str) -> tuple[str, str]:
    lowered = name.casefold()
    policy = "agnostic"
    masking = "masked" if lowered.endswith(("_m", "_mu", "_tum", "_tumu")) else "unmasked"
    for suffix in POLICY_SUFFIXES:
        if lowered.endswith(suffix):
            policy = suffix.removeprefix("_")
            break
    return policy, masking


def instruction_variant_form(mnemonic: str, policy: str, masking: str) -> str:
    if policy in {"", "agnostic", "default"}:
        return f"{mnemonic} [masked]" if masking == "masked" else mnemonic
    return f"{mnemonic} [{policy}]"


def classify_intrinsic_path(rel_path: Path) -> tuple[int, str, str]:
    text = rel_path.as_posix().casefold()
    rules = [
        ("vector-crypto", "Vector Crypto", ""),
        ("bfloat16", "BFloat16", ""),
        ("00_vector_loads_and_stores", "Loads and Stores", ""),
        ("01_vector_loads_and_stores_segment", "Loads and Stores", "Segment"),
        ("02_vector_integer_arithmetic", "Arithmetic", ""),
        ("03_vector_fixed-point_arithmetic", "Fixed-Point", ""),
        ("04_vector_floating-point", "Floating-Point", ""),
        ("05_vector_reduction_operations", "Reductions", ""),
        ("06_vector_mask", "Mask Operations", ""),
        ("07_vector_permutation", "Permute/Move", ""),
        ("08_miscellaneous_vector_utility", "Utility", ""),
        ("09_zvdot4a8i", "Dot Product", ""),
        ("10_zvfofp8min", "OFP8 Conversion", ""),
        ("11_zvfofp8min", "OFP8 Conversion", ""),
        ("12_zvfofp8min", "OFP8 Conversion", ""),
        ("13_zvfofp8min", "OFP8 Conversion", ""),
        ("14_zvabd", "Absolute Difference", ""),
    ]
    for rank, (needle, category, subcategory) in enumerate(rules):
        if needle in text:
            return rank, category, subcategory
    return 999, "RVV", ""


def infer_intrinsic_isa(rel_path: Path, matched_instruction: dict[str, object] | None) -> list[str]:
    if matched_instruction is not None:
        return list(matched_instruction["isa"])
    text = rel_path.as_posix()
    if "vector-crypto" in text:
        return ["Zvkned"]
    if "bfloat16" in text:
        return ["Zvfbfmin"]
    match = re.search(r"/(zv[a-z0-9]+)", text.casefold())
    if match:
        return [match.group(1)]
    return ["V"]


def normalize_signature(signature: str) -> str:
    return " ".join(part.strip() for part in signature.splitlines()).strip()


def collect_intrinsic_entries(rvv_root: Path) -> dict[str, dict[str, object]]:
    entries: dict[str, dict[str, object]] = {}
    for path in sorted((rvv_root / "auto-generated").rglob("*.adoc")):
        if "api-testing" in path.parts:
            continue
        rel_path = path.relative_to(rvv_root)
        rank, category, subcategory = classify_intrinsic_path(rel_path)
        text = path.read_text()
        for match in INTRINSIC_SIGNATURE_RE.finditer(text):
            name = match.group("name")
            signature = normalize_signature(match.group("sig"))
            entry = entries.setdefault(
                name,
                {
                    "name": name,
                    "signatures": set(),
                    "best_rank": rank,
                    "category": category,
                    "subcategory": subcategory,
                    "path": rel_path.as_posix(),
                },
            )
            entry["signatures"].add(signature)
            if rank < int(entry["best_rank"]):
                entry["best_rank"] = rank
                entry["category"] = category
                entry["subcategory"] = subcategory
                entry["path"] = rel_path.as_posix()
    return entries


def build_instruction_lookup(
    base_instructions: dict[str, dict[str, object]],
) -> list[tuple[str, str]]:
    names = {mnemonic: mnemonic for mnemonic in base_instructions}
    aliases = PSEUDO_INSTRUCTIONS | INTRINSIC_NAMES
    names |= {p: real for p, real in aliases.items() if real in base_instructions}
    lookup = {(name.replace(".", "_"), mnemonic) for name, mnemonic in names.items()}
    return sorted(lookup, key=lambda item: (-len(item[0]), item[0]))


def infer_instruction_mnemonic(name: str, lookup: list[tuple[str, str]]) -> str:
    stem = name.removeprefix("__riscv_").casefold()
    for suffix in POLICY_SUFFIXES:
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    for mangled, mnemonic in lookup:
        if stem == mangled or stem.startswith(mangled + "_"):
            return mnemonic
    return ""


def _name_part(stem: str, parts: dict[str, str]) -> str:
    return next((p for p in parts if stem == p or stem.startswith(p + "_")), "")


def _prototype(signature: str) -> tuple[str, tuple[str, ...]]:
    """(return type, argument types) of one C prototype."""
    head, _, arguments = signature.partition("(")
    types = (a.strip().rpartition(" ")[0] for a in arguments.rstrip(");").split(","))
    return head.split()[0], tuple(types)


def _overloads(short: str, explicit: str) -> bool:
    """Whether the overloaded name ``short`` drops only operand and type parts of ``explicit``."""
    first, *rest = short.split("_")
    head, *tail = explicit.split("_")
    modifiers = {"sat", "rod", "rtz"}
    if head != first or modifiers & set(rest) != modifiers & set(tail):
        return False
    remaining = iter(tail)
    return all(any(t == part or t.startswith(part + "m") for t in remaining) for part in rest)


def intrinsic_mnemonics(
    entries: dict[str, dict[str, object]], lookup: list[tuple[str, str]]
) -> dict[str, list[str]]:
    """``intrinsic name -> mnemonics``.

    An overloaded name has no operand part. Its prototypes are those of explicit
    intrinsics, and these name the instructions.
    """
    found: dict[str, list[str]] = {}
    explicit: dict[tuple, list[tuple[str, str]]] = defaultdict(list)
    overloaded = []
    for name, entry in entries.items():
        stem = name.removeprefix("__riscv_")
        if _name_part(stem, PSEUDO_INTRINSICS) not in ("", "vsetvl", "vsetvlmax"):
            found[name] = []
        elif "overloaded" in str(entry["path"]):
            overloaded.append(name)
        else:
            mnemonic = infer_instruction_mnemonic(name, lookup)
            found[name] = [mnemonic] if mnemonic else []
            for signature in entry["signatures"]:
                key = (infer_intrinsic_policy(name)[0], _prototype(signature))
                explicit[key].append((stem, mnemonic))
    for name in overloaded:
        # The policy only: an overloaded name has no _m suffix.
        policy = infer_intrinsic_policy(name)[0]
        stem = name.removeprefix("__riscv_")
        for suffix in (*POLICY_SUFFIXES, "_m", "_rm"):
            stem = stem.removesuffix(suffix)
        matches = {
            mnemonic
            for signature in entries[name]["signatures"]
            for other, mnemonic in explicit.get((policy, _prototype(signature)), [])
            if mnemonic and _overloads(stem, other)
        }
        found[name] = sorted(matches)
    return found


def intrinsic_text(
    name: str,
    signatures: list[str],
    mnemonics: list[str],
    base_instructions: dict[str, dict[str, object]],
    overloaded: bool,
) -> tuple[str, str, str]:
    """(description, semantics, specification anchor) of one intrinsic."""
    stem = name.removeprefix("__riscv_")
    if pseudo := _name_part(stem, PSEUDO_INTRINSICS):
        text = PSEUDO_INTRINSICS[pseudo]
        return text, text, f"pseudo-{pseudo}"
    suffix = next((s.removeprefix("_") for s in (*POLICY_SUFFIXES, "_m") if stem.endswith(s)), "")
    returned, _ = _prototype(signatures[0])
    arguments = " ".join(signatures).replace(",", " ").replace(")", " ").split()
    # A store or a scalar result has no destination register group, so no tail.
    if returned.startswith("v") and returned != "void":
        lines = [POLICY_TEXT[suffix]]
    else:
        lines = ["_m: masked by vm." if suffix == "m" else "Unmasked."]
    anchor = "policy-and-masked-naming-scheme"
    if "frm" in arguments:
        lines.append("_rm: frm sets the floating-point rounding mode (__RISCV_FRM_*).")
        anchor = "explicit-frm"
    if "vxrm" in arguments:
        lines.append("vxrm sets the fixed-point rounding mode (__RISCV_VXRM_*).")
    if "*new_vl" in arguments:
        lines.append("new_vl receives the vl that the fault-only-first load leaves.")
    if any("seg" in m for m in mnemonics):
        lines.append("Segment access: each field has its own register group, held in a tuple.")
    if overloaded and len(mnemonics) > 1:
        lines.append("Overloaded name: the argument types select the instruction.")

    if expanded := _name_part(stem, EXPANDED_PSEUDO):
        description = EXPANDED_PSEUDO[expanded]
    elif not mnemonics:
        description = "The RISC-V unified database has no instruction for this intrinsic."
    elif len(mnemonics) > 1:
        description = f"Overloaded intrinsic for {', '.join(mnemonics)}."
    else:
        mnemonic = mnemonics[0]
        alias = next(
            (
                p
                for p, real in PSEUDO_INSTRUCTIONS.items()
                if real == mnemonic and _name_part(stem, {p.replace(".", "_"): ""})
            ),
            "",
        )
        label = f"{alias} (pseudoinstruction of {mnemonic})" if alias else mnemonic
        summary = str(base_instructions[mnemonic]["summary"])
        description = f"{label}: {summary}" if summary else f"{label}."
    return description, "\n".join(lines), anchor


def synthesize_instruction_records(
    base_instructions: dict[str, dict[str, object]],
    variant_requests: dict[str, set[tuple[str, str]]],
) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for mnemonic in sorted(base_instructions):
        base = base_instructions[mnemonic]
        variants = {("agnostic", "unmasked")} | set(variant_requests.get(mnemonic, set()))
        for policy, masking in sorted(variants):
            form = instruction_variant_form(mnemonic, policy, masking)
            metadata = {
                "category": str(base["category"]),
                "extension": str(base["extension"]),
                "policy": policy,
                "masking": masking,
                "tail_policy": "undisturbed" if "tu" in policy else "agnostic",
            }
            if masking == "masked":
                metadata["mask_policy"] = "undisturbed" if "mu" in policy else "agnostic"
            records.append(
                {
                    "mnemonic": mnemonic,
                    "form": form,
                    "summary": base["summary"],
                    "isa": base["isa"],
                    "url": base["url"],
                    "description": {
                        "Description": base["description"],
                        "Operation": base["operation"],
                        "Syntax": base.get("syntax", ""),
                        "Source": base.get("source", ""),
                    },
                    "metadata": metadata,
                    "policy": policy,
                    "masking": masking,
                    "encoding": base.get("encoding") or [],
                }
            )
    return records


def build_intrinsics_bundle(
    rvv_root: Path,
    base_instructions: dict[str, dict[str, object]],
) -> tuple[list[dict[str, object]], dict[str, set[tuple[str, str]]]]:
    lookup = build_instruction_lookup(base_instructions)
    entries = collect_intrinsic_entries(rvv_root)
    linked = intrinsic_mnemonics(entries, lookup)
    variant_requests: dict[str, set[tuple[str, str]]] = defaultdict(set)
    records: list[dict[str, object]] = []

    for name in sorted(entries):
        entry = entries[name]
        signatures = sorted(entry["signatures"])
        policy, masking = infer_intrinsic_policy(name)
        mnemonics = linked[name]
        matched = base_instructions[mnemonics[0]] if mnemonics else None
        isa = infer_intrinsic_isa(Path(str(entry["path"])), matched)
        refs: list[dict[str, str]] = []
        rendered_instructions: list[str] = []
        for mnemonic in mnemonics:
            form = instruction_variant_form(mnemonic, policy, masking)
            refs.append(
                {
                    "name": mnemonic,
                    "form": form,
                    "isa": "/".join(base_instructions[mnemonic]["isa"]),
                    "policy": policy,
                    "masking": masking,
                    "tail_policy": "undisturbed" if "tu" in policy else "agnostic",
                    "mask_policy": ("undisturbed" if "mu" in policy else "agnostic")
                    if masking == "masked"
                    else "",
                }
            )
            rendered_instructions.append(form)
            variant_requests[mnemonic].add((policy, masking))

        description, semantics, anchor = intrinsic_text(
            name, signatures, mnemonics, base_instructions, "overloaded" in str(entry["path"])
        )
        records.append(
            {
                "name": name,
                "signature": signatures[0],
                "description": description,
                "header": "riscv_vector.h",
                "url": f"{RVV_SPEC_URL}#{anchor}",
                "isa": isa,
                "category": entry["category"],
                "subcategory": entry["subcategory"],
                "instructions": rendered_instructions,
                "instruction_refs": refs,
                "metadata": {
                    "policy": policy,
                    "masking": masking,
                    "tail_policy": "undisturbed" if "tu" in policy else "agnostic",
                    **(
                        {"mask_policy": "undisturbed" if "mu" in policy else "agnostic"}
                        if masking == "masked"
                        else {}
                    ),
                    "source_path": str(entry["path"]),
                },
                "doc_sections": {
                    "Prototype": "\n".join(signatures),
                    "Notes": semantics,
                },
            }
        )
    return records, variant_requests


def collect_base_instructions(udb_root: Path) -> dict[str, dict[str, object]]:
    instructions: dict[str, dict[str, object]] = {}
    blob = f"{UDB_PROJECT_URL}/blob/{git_rev(udb_root)}"
    for path in iter_instruction_files(udb_root):
        parsed = parse_instruction_file(path, f"{blob}/{path.relative_to(udb_root).as_posix()}")
        if not parsed:
            continue
        mnemonic = str(parsed["mnemonic"])
        instructions.setdefault(mnemonic, parsed)
    return instructions


def add_manual(instructions: dict[str, dict[str, object]], isa_root: Path, sail_root: Path) -> None:
    # A placeholder is not a text: the manual can give one, and the page shows none.
    for parsed in instructions.values():
        if str(parsed["summary"]).startswith("No synopsis"):
            parsed["summary"] = ""
        if parsed["description"] == "No description available.":
            parsed["description"] = ""
    manual = manual_entries(isa_root, git_rev(isa_root), list(instructions))
    sail = sail_entries(sail_root, git_rev(sail_root), list(instructions))
    for mnemonic in manual.keys() | sail.keys():
        apply_manual(instructions[mnemonic], manual.get(mnemonic, {}), sail.get(mnemonic, {}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--udb-root", type=Path, help="existing unified-db clone (default: fresh temp clone)"
    )
    parser.add_argument(
        "--rvv-root", type=Path, help="existing rvv-intrinsic-doc clone (default: fresh temp clone)"
    )
    parser.add_argument(
        "--isa-root", type=Path, help="existing riscv-isa-manual clone (default: fresh temp clone)"
    )
    parser.add_argument(
        "--sail-root", type=Path, help="existing sail-riscv clone (default: fresh temp clone)"
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    # RISCV_UDB_COMMIT must be a full commit sha: HEAD is compared to it as a string.
    udb_commit = os.environ.get("RISCV_UDB_COMMIT") or DEFAULT_UDB_COMMIT
    isa_commit = os.environ.get("RISCV_ISA_MANUAL_COMMIT") or DEFAULT_ISA_MANUAL_COMMIT
    sail_commit = os.environ.get("RISCV_SAIL_COMMIT") or DEFAULT_SAIL_COMMIT
    with tempfile.TemporaryDirectory(prefix="riscv-sources-") as tmp:
        udb_root = args.udb_root or Path(tmp) / "riscv-unified-db"
        rvv_root = args.rvv_root or Path(tmp) / "riscv-rvv-intrinsic-doc"
        isa_root = args.isa_root or Path(tmp) / "riscv-isa-manual"
        sail_root = args.sail_root or Path(tmp) / "sail-riscv"
        ensure_git_repo(udb_root, UDB_PROJECT_URL, udb_commit)
        ensure_git_repo(sail_root, SAIL_PROJECT_URL, sail_commit)
        ensure_git_repo(isa_root, ISA_PROJECT_URL, isa_commit)
        # Unpinned on purpose: base CI cloned the rvv-intrinsic-doc default branch.
        ensure_git_repo(rvv_root, RVV_PROJECT_URL)

        args.out_dir.mkdir(parents=True, exist_ok=True)

        base_instructions = collect_base_instructions(udb_root)
        add_manual(base_instructions, isa_root, sail_root)
        intrinsics, variant_requests = build_intrinsics_bundle(rvv_root, base_instructions)
        instructions = synthesize_instruction_records(base_instructions, variant_requests)

        instructions_payload = {
            "format": "riscv-unified-db-v1",
            "upstream_repo": UDB_PROJECT_URL,
            "upstream_commit": git_rev(udb_root),
            "instructions": instructions,
        }
        intrinsics_payload = {
            "format": "riscv-rvv-intrinsics-v1",
            "upstream_repo": RVV_PROJECT_URL,
            "upstream_commit": git_rev(rvv_root),
            "intrinsics": intrinsics,
        }

    (args.out_dir / "unified_db_bundle.json").write_text(
        json.dumps(instructions_payload, indent=2) + "\n"
    )
    (args.out_dir / "rvv_intrinsics_bundle.json").write_text(
        json.dumps(intrinsics_payload, indent=2) + "\n"
    )

    print(f"wrote {args.out_dir / 'unified_db_bundle.json'} instructions={len(instructions)}")
    print(f"wrote {args.out_dir / 'rvv_intrinsics_bundle.json'} intrinsics={len(intrinsics)}")


if __name__ == "__main__":
    main()
