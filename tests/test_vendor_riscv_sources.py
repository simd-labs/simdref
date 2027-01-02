"""Docs links that tools/vendor_riscv_sources.py gives RISC-V vector instructions."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import vendor_riscv_sources as vendor  # noqa: E402

from simdref.riscv import _infer_intrinsic_policy  # noqa: E402

YAML = "https://github.com/riscv/riscv-unified-db/blob/c0ffee/spec/std/isa/inst/X/x.yaml"

ADD_YAML = """\
$schema: "inst_schema.json#"
kind: instruction
name: add
long_name: Integer add
description: Add xs1 to xs2.
definedBy:
  extension:
    name: I
assembly: xd, xs1, xs2
encoding:
  match: 0000000----------000-----0110011
operation(): X[xd] = X[xs1] + X[xs2];
"""


def test_spec_extensions_link_their_docs_page():
    assert vendor.instruction_doc_url(["V"], YAML) == vendor.V_DOC_URL
    assert vendor.instruction_doc_url(["Zvkned"], YAML) == vendor.VECTOR_CRYPTO_DOC_URL
    assert vendor.instruction_doc_url(["Zvbb"], YAML) == vendor.VECTOR_CRYPTO_DOC_URL
    assert vendor.instruction_doc_url(["Zvfbfwma"], YAML) == vendor.BFLOAT16_DOC_URL


def test_extension_without_docs_page_links_upstream_yaml(tmp_path):
    # Zvdot4a8i is in no chapter of the ISA manual.
    path = tmp_path / "vdot4a.vv.yaml"
    path.write_text(
        "name: vdot4a.vv\n"
        "long_name: Vector 4-element signed-signed dot-product accumulate (vector-vector)\n"
        "description: |\n  Computes the dot product.\n"
        "definedBy:\n  extension:\n    name: Zvdot4a8i\n"
        "operation(): |\n"
    )
    parsed = vendor.parse_instruction_file(path, YAML)
    assert parsed["isa"] == ["Zvdot4a8i"]
    assert parsed["url"] == YAML


def test_yaml_fields_are_parsed_not_line_scraped(tmp_path):
    """Spec 33 (U8): the YAML unit reads the fields as parsed values.

    Inline ``operation():`` text and plain scalar descriptions land on the
    record, and the encoding rows are computed at vendor time.
    """
    # Mutation: the old block-only line scrape drops the text -> asserts fail.
    path = tmp_path / "add.yaml"
    path.write_text(ADD_YAML)
    parsed = vendor.parse_instruction_file(path, YAML)
    assert parsed["operation"] == "X[xd] = X[xs1] + X[xs2];"
    assert parsed["description"] == "Add xs1 to xs2."
    assert parsed["summary"] == "Integer add."
    assert parsed["encoding"] == [["", 32, 0xFE00707F, 0x33]]


def _row(tmp_path, mnemonic: str, summary: str, description: str) -> dict:
    path = tmp_path / f"{mnemonic}.yaml"
    path.write_text(f"name: {mnemonic}\nlong_name: {summary}\ndescription: {description}\n")
    return vendor.parse_instruction_file(path, YAML)


# mnemonic: the upstream text, words the row must have, words it must not have.
FALSE_UPSTREAM_TEXT = {
    "vl2re16.v": (
        "Load 2 elements with register stride",
        "with stride in xs2, using vector mask vm",
        "whole",
        "xs2|elements",
    ),
    "vs8r.v": (
        "Store 8 elements with register stride",
        "Stores vs2 with stride in xs2",
        "whole|vs3",
        "xs2|vs2",
    ),
    "vluxei8.v": (
        "Load 1 element of 8 bits with index",
        "8-bit elements with index register vs1",
        "8-bit indices|SEW-bit elements|vs2",
        "8-bit elements|vs1",
    ),
    "vsoxseg3ei16.v": (
        "Store 3 elements of 16 bits with index",
        "16-bit elements with vs1",
        "16-bit indices|3 SEW-bit fields|vs3|element order",
        "16-bit elements|vs1",
    ),
    "vlseg2e32.v": (
        "Segmented load",
        "Loads 2 segments of 32-bit elements",
        "segments of 2",
        "2 segments",
    ),
    "vssseg2e8.v": ("Strided store", "Stores 2 segments from vector register vs2", "vs3", "vs2"),
    "vsse8.v": (
        "Strided store",
        "Stores elements from vector register vs2 to memory",
        "vs3",
        "vs2",
    ),
    "vssub.vv": ("Vector subtraction", "Performs subtraction", "saturat|signed", "unsigned"),
    "vssubu.vx": (
        "Vector unsigned subtraction",
        "Performs subtraction",
        "saturat|unsigned|xs1",
        "vs1",
    ),
    "vsmul.vv": (
        "Vector signed multiplication",
        "Performs signed multiplication",
        "saturat|rounding|fractional",
        "",
    ),
    "vssrl.vx": (
        "Shift right logical by vector",
        "Shift amount in vector register vs1",
        "scaling|vxrm|xs1",
        "vs1|by vector",
    ),
    "vssra.vi": ("Signed shift right", "Shifts right", "scaling|vxrm|immediate", ""),
    "vnclipu.wv": (
        "Narrowing clip",
        "Clip values from vector register vs1",
        "shift|vs1|unsigned",
        "clip values",
    ),
    "vsetvli": (
        "Set vector length immediate",
        "Sets vl based on immediate values",
        "xs1|vtype",
        "length immediate|immediate values",
    ),
    "vslideup.vi": (
        "Slide up",
        "Slides up by 1 position, inserting immediate value",
        "offset",
        "by 1|inserting",
    ),
    "vslidedown.vx": (
        "Slide down",
        "Slides down by 1 position, inserting xs1",
        "offset|xs1",
        "by 1|inserting",
    ),
    "vzext.vf4": ("Vector zero-extend", "The operation extends SEW to 4×SEW", "SEW/4", "to 4"),
    "vsub.vx": (
        "Subtraction",
        "Subtracts elements of vs2 from scalar xs1",
        "Subtracts scalar xs1 from",
        "from scalar",
    ),
    "vmv.v.v": (
        "Vector register move",
        "Copies vs2 to vd, using vector mask vm",
        "vs1|no mask",
        "vs2|vm",
    ),
    "vfmv.s.f": (
        "Vector scalar to floating-point move",
        "Moves fs1 to all elements of vd",
        "element 0",
        "all elements",
    ),
    "vwsub.vv": (
        "Vector widening subtraction",
        "Subtracts, widens the results",
        "2*SEW",
        "widens the results",
    ),
    "vmslt.vv": (
        "Vector mask less than",
        "Supports vector masking and follows vector tail policy.",
        "tail-agnostic",
        "follows vector tail",
    ),
}


@pytest.mark.parametrize("mnemonic", FALSE_UPSTREAM_TEXT)
def test_false_upstream_text_is_replaced(tmp_path, mnemonic):
    summary, description, wanted, unwanted = FALSE_UPSTREAM_TEXT[mnemonic]
    row = _row(tmp_path, mnemonic, summary, description)
    text = f"{row['summary']} {row['description']}".casefold()
    assert all(word.casefold() in text for word in wanted.split("|")), text
    assert not any(word and word.casefold() in text for word in unwanted.split("|")), text


def test_row_with_no_synopsis_gets_no_invented_text(tmp_path):
    row = _row(tmp_path, "vssrl.vv", "No synopsis available", "No description available.")
    assert row["summary"] == "No synopsis available."
    assert row["description"] == "No description available."


@pytest.mark.parametrize(
    ("intrinsic", "expected"),
    [
        ("__riscv_vneg_v_i32m1", "vrsub.vx"),
        ("__riscv_vnot_v_u8mf8_tumu", "vxor.vi"),
        ("__riscv_vncvt_x_x_w_i16m1_m", "vnsrl.wx"),
        ("__riscv_vwcvtu_x_x_v_u16m2", "vwaddu.vx"),
        ("__riscv_vfabs_v_f32m1_mu", "vfsgnjx.vv"),
        ("__riscv_vmsgeu_vv_u32m1_b32", "vmsleu.vv"),
        ("__riscv_vmfgt_vv_f32m1_b32", "vmflt.vv"),
        ("__riscv_vmset_m_b8", "vmxnor.mm"),
        # Two instructions, the first with the opposite predicate.
        ("__riscv_vmsge_vx_i32m1_b32", ""),
    ],
)
def test_pseudoinstruction_intrinsic_links_the_base_instruction(intrinsic, expected):
    base = dict.fromkeys([*vendor.PSEUDO_INSTRUCTIONS.values(), "vmslt.vx"], {})
    lookup = vendor.build_instruction_lookup(base)
    assert vendor.infer_instruction_mnemonic(intrinsic, lookup) == expected


@pytest.mark.parametrize("infer", [vendor.infer_intrinsic_policy, _infer_intrinsic_policy])
@pytest.mark.parametrize(
    ("intrinsic", "expected"),
    [
        # The "_m_" of the mnemonic vcpop.m, viota.m or vmmv.m is not a mask suffix.
        ("__riscv_vcpop_m_b1", ("agnostic", "unmasked")),
        ("__riscv_vcpop_m_b1_m", ("agnostic", "masked")),
        ("__riscv_viota_m_u16m1_tu", ("tu", "unmasked")),
        ("__riscv_viota_m_u16m1_tumu", ("tumu", "masked")),
        ("__riscv_vmmv_m_b1", ("agnostic", "unmasked")),
    ],
)
def test_mask_suffix_is_the_end_of_the_name(infer, intrinsic, expected):
    assert infer(intrinsic) == expected


MANUAL_VECTOR = """\
=== Vector Fused Multiply-Add

All four varieties of fused multiply-add are provided, and in two destructive forms.

----
# FP multiply-accumulate, overwrites addend
vfmacc.vv vd, vs1, vs2, vm    # vd[i] = (vs1[i] * vs2[i]) + vd[i]
vfmacc.vf vd, rs1, vs2, vm    # vd[i] = (f[rs1] * vs2[i]) + vd[i]

# FP negate multiply-accumulate
vfnmacc.vv vd, vs1, vs2, vm   # vd[i] = -(vs1[i] * vs2[i]) - vd[i]
----

=== Vector Single-Width Integer Add

Integer adds are provided.

----
# Integer adds.
vadd.vx vd, vs2, rs1, vm
vrsub.vx vd, vs2, rs1, vm
----
"""

# One execute clause for a group, as in the vector files of sail-riscv.
SAIL_VECTOR = """\
mapping encdec_fx : fx <-> bits(6) = {
  FX_ADD <-> 0b000000,
  FX_SUB <-> 0b000010,
}

mapping clause encdec = VXT(funct6, vm, vs2, rs1, vd)
  <-> encdec_fx(funct6) @ vm @ encdec_vreg(vs2) @ encdec_reg(rs1) @ 0b100 @ encdec_vreg(vd) @ 0b1010111

function clause execute VXT(funct6, vm, vs2, rs1, vd) = {
  match funct6 {
    FX_ADD => add(vm),
    FX_SUB => sub(vm)
  }
}

mapping fx_mnemonic : fx <-> string = {
  FX_ADD <-> "vadd.vx",
  FX_SUB <-> "vsub.vx",
}

mapping clause assembly = VXT(funct6, vm, vs2, rs1, vd)
  <-> fx_mnemonic(funct6) ^ spc() ^ vreg_name(vd)
"""

MANUAL_CRYPTO = """\
=== insn:vandn.vv[] instruction

Synopsis::
Bitwise And-Not

Description::
A bitwise and-not operation is performed.

Operation::
[source,sail]
----
function clause execute (VANDN(vs2)) = { RETIRE_SUCCESS }
----
"""


def test_manual_gives_each_vector_page_its_own_line(tmp_path, monkeypatch):
    source = tmp_path / "src" / "unpriv"
    source.mkdir(parents=True)
    (source / "vector-common.adoc").write_text(MANUAL_VECTOR)
    (source / "zvbb.adoc").write_text(MANUAL_CRYPTO)
    monkeypatch.setattr(vendor, "git_rev", lambda _repo: "c0ffee")
    empty = {"summary": "", "description": "", "operation": ""}
    mnemonics = ("vfmacc.vf", "vandn.vv", "vadd.vx", "vrsub.vx")
    rows = {m: {"mnemonic": m, "encoding": [], **empty} for m in mnemonics}
    # A loop of the unified-db that ignores the mask, and no operation at all.
    rows["vadd.vx"]["operation"] = "unmasked loop"
    rows["vadd.vx"]["encoding"] = [["", 32, 0xFC00707F, 0x00004057]]
    sail = tmp_path / "sail" / "model"
    sail.mkdir(parents=True)
    (sail / "v.sail").write_text(SAIL_VECTOR)
    vendor.add_manual(rows, tmp_path, tmp_path / "sail")
    add = rows["vadd.vx"]
    assert "add(vm)" in add["operation"] and "sub(vm)" not in add["operation"]
    assert "clause VXT (BSD-2-Clause)" in add["source"] and "v.sail?plain=1#L9" in add["source"]
    # A line that is only syntax is no operation.
    assert add["syntax"].startswith("# Integer adds.")
    assert rows["vrsub.vx"]["operation"] == "" and "vrsub.vx vd" in rows["vrsub.vx"]["syntax"]
    macc = rows["vfmacc.vf"]
    assert macc["description"].startswith("All four varieties")
    lines = [line for line in macc["operation"].splitlines() if not line.startswith("#")]
    assert [line.split()[0] for line in lines] == ["vfmacc.vf"]
    assert "(CC BY 4.0)" in macc["source"] and "c0ffee/src/unpriv/" in macc["source"]
    assert rows["vandn.vv"]["summary"] == "Bitwise And-Not."
    assert rows["vandn.vv"]["operation"].startswith("function clause execute")


def test_sail_clause_with_another_funct6_is_refused(tmp_path, monkeypatch):
    sail = tmp_path / "model"
    sail.mkdir()
    (sail / "v.sail").write_text(SAIL_VECTOR.replace("FX_ADD <-> 0b000000", "FX_ADD <-> 0b000001"))
    monkeypatch.setattr(vendor, "git_rev", lambda _repo: "c0ffee")
    monkeypatch.setattr(vendor, "manual_entries", lambda *_a: {})
    row = {"mnemonic": "vadd.vx", "summary": "", "description": "", "operation": ""}
    row["encoding"] = [["", 32, 0xFC00707F, 0x00004057]]
    with pytest.raises(SystemExit, match="another funct6"):
        vendor.add_manual({"vadd.vx": row}, tmp_path, tmp_path)


def test_unified_db_emphasis_marks_are_removed(tmp_path):
    row = _row(
        tmp_path, "cbo.clean", "Clean", "Cleans the __address__ in _xs1_, not xs1_x, nor ***."
    )
    assert row["description"] == "Cleans the address in xs1, not xs1_x, nor ***."


def test_intrinsic_page_names_its_instruction_policy_and_rounding(tmp_path):
    folder = tmp_path / "auto-generated"
    (folder / "intrinsic_funcs").mkdir(parents=True)
    (folder / "overloaded_intrinsic_funcs").mkdir()
    (folder / "intrinsic_funcs" / "04_vector_floating-point_intrinsics.adoc").write_text(
        "vfloat32m1_t __riscv_vfadd_vv_f32m1_rm_tum(vbool32_t vm, vfloat32m1_t vd, "
        "vfloat32m1_t vs2, vfloat32m1_t vs1, unsigned int frm, size_t vl);\n"
        "vint32m1_t __riscv_vreinterpret_v_f32m1_i32m1(vfloat32m1_t src);\n"
        "size_t __riscv_vsetvl_e32m1(size_t avl);\n"
    )
    (folder / "overloaded_intrinsic_funcs" / "04_vector_floating-point_intrinsics.adoc").write_text(
        "vfloat32m1_t __riscv_vfadd_tum(vbool32_t vm, vfloat32m1_t vd, vfloat32m1_t vs2, "
        "vfloat32m1_t vs1, unsigned int frm, size_t vl);\n"
    )
    base = {
        m: {"summary": f"Summary of {m}.", "isa": ["V"]} for m in ("vfadd.vv", "vsetvli", "vsetvl")
    }
    records, _ = vendor.build_intrinsics_bundle(tmp_path, base)
    rows = {row["name"].removeprefix("__riscv_"): row for row in records}
    for name in ("vfadd_vv_f32m1_rm_tum", "vfadd_tum"):
        row = rows[name]
        assert row["description"] == "vfadd.vv: Summary of vfadd.vv."
        assert "_tum: masked" in row["doc_sections"]["Notes"]
        assert "_rm: frm" in row["doc_sections"]["Notes"]
        assert row["url"].endswith("rvv-intrinsic-spec.adoc#explicit-frm")
    cast = rows["vreinterpret_v_f32m1_i32m1"]
    assert "Makes no instruction" in cast["description"]
    assert cast["url"].endswith("#pseudo-vreinterpret")
    # vsetvl reads AVL and an immediate vtype; the instruction vsetvl takes vtype in a register.
    assert [ref["name"] for ref in rows["vsetvl_e32m1"]["instruction_refs"]] == ["vsetvli"]


def test_all_of_extensions_are_all_listed(tmp_path):
    path = tmp_path / "fleq.h.yaml"
    path.write_text(
        "name: fleq.h\nlong_name: Quiet compare\n"
        "definedBy:\n  extension:\n    allOf:\n      - name: Zfa\n      - name: Zfh\n"
    )
    assert vendor.parse_instruction_file(path, YAML)["isa"] == ["Zfa", "Zfh"]
