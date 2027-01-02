"""An Arm intrinsic links to the instruction forms that match its ACLE operands.

The rows are keys of the AARCHMRS catalog, the references are ACLE text.
"""

from __future__ import annotations

import json

import pytest

from simdref.ingest_catalog import link_records, parse_arm_intrinsics_json_bundle
from simdref.models import InstructionRecord, IntrinsicRecord

O = "<OPT_SPACE>"
ROWS = {
    # The size bits of the fp16 group are fixed: 4S stands for 4H and 8H.
    "FMLA (V0.4S, V1.4S, V2.4S)": "asimdsamefp16",
    "FMLA (V0.4S, V1.4S, V2.4S) [FMLA_asimdsame_only]": "asimdsame",
    "FMLA (V0.4S, V1.4S, V2.H[<index__8>])": "asimdelem",
    "FMLA (<Zda>.4S, P0/M, Z1.4S, Z2.4S)": "sve_fp_3op_p_zds_a",
    "FMLA (<Zda>.S, Z1.S, Z2.S[#0])": "sve_fp_fma_by_indexed_elem",
    "FMLA (<Zda>.D, Z1.D, Z2.D[#0])": "sve_fp_fma_by_indexed_elem",
    f"FMLA (Z3.4S[<Wv>, #0<optional_comma_VGx2>], {{{O}<Zn1>.4S-<Zn2>.4S{O}}}, Z2.4S)": "mortlach",
    f"LD1 ({{{O}V0.4S, V1.4S, V2.4S, V3.4S{O}}}, [<XnSP_option>])": "asisdlse",
    f"LD1 ({{{O}V0.4S, V1.4S{O}}}, [<XnSP_option>])": "asisdlse",
    f"LD1 ({{{O}V0.4S{O}}}, [<XnSP_option>])": "asisdlse",
    f"LD1 ({{{O}V0.4S{O}}}, [<XnSP_option>], X2)": "asisdlsep",
    f"LD1 ({{{O}V0.S{O}}}[<index__3>], [<XnSP_option>])": "asisdlso",
    f"LD1 ({{{O}V0.D{O}}}[<index__4>], [<XnSP_option>])": "asisdlso",
    "SMULL (<XdOrXZR__6>, <WnOrWZR__5>, <WmOrWZR__6>)": "dp_3src",
    "SMULL (V0.<Ta_option__3>, V1.<Tb_option__3>, V2.<Tb_option__3>)": "asimddiff",
    "SMULL (V0.<Ta_option__4>, V1.<Tb_option__4>, VV2.<Ts_option__5>[<index_option>])": "asimdelem",
    f"LD2 ({{{O}V0.4S, V1.4S{O}}}, [<XnSP_option>])": "asisdlse",
    "DUP (V0.4S, <R_option__3><Rn_option__2>)": "asimdins",
    "DUP (V0.4S, V1.<Ts_option>[#0])": "asimdins",
    "DUP (<V_option__3><d>, V1.4S[#0])": "asisdone",
    "FCVTZS (<V_option__9><d>, <V_option__9><n__3>)": "asisdmisc",
    "FCVTZS (<WdOrWZR>, S1)": "float2int",
    "FCVTZS (<XdOrXZR__6>, S1)": "float2int",
    "FCVTZS (V0.4S, V1.4S)": "asimdmisc",
}


def _linked(name: str, form: str, signature: str = "void probe(void)") -> list[str]:
    rows = [
        InstructionRecord(
            mnemonic=text.split()[0],
            form=text,
            summary="x",
            architecture="arm",
            isa=["NEON"],
            metadata={"group": group},
        )
        for text, group in ROWS.items()
    ]
    intrinsic = IntrinsicRecord(
        name="probe",
        signature=signature,
        description="",
        header="arm_neon.h",
        architecture="arm",
        isa=["NEON"],
        instruction_refs=[{"name": name, "form": form, "architecture": "arm"}],
    )
    link_records([intrinsic], rows)
    by_key = {row.db_key: row.form for row in rows}
    return [by_key[ref["key"]] for ref in intrinsic.instruction_refs if ref.get("key")]


@pytest.mark.parametrize(
    ("name", "form", "expected"),
    [
        ("LD1", "{Vt.4S},[Xn]", 9),
        ("LD1", "{Vt.4S - Vt2.4S},[Xn]", 8),
        ("LD1", "{Vt.S}[lane],[Xn]", 11),
        ("FMLA", "Vd.4S,Vn.4S,Vm.4S", 1),
        ("FMLA", "Vd.4H,Vn.4H,Vm.4H", 0),
        ("FMLA", "Vd.4H,Vn.4H,Vm.H[lane]", 2),
        ("FMLA", "Zda.S, Pg/M, Zn.S, Zm.S", 3),
        ("FMLA", "Zda.S, Zn.S, Zm.S[imm_index]", 4),
        ("SMULL2", "Vd.8H,Vn.16B,Vm.16B", 14),
        ("SMULL2", "Vd.4S,Vn.8H,Vm.H[0]", 15),
        ("LD2", "{Vt.4S - Vt2.4S},[Xn]", 16),
    ],
)
def test_a_reference_links_to_the_form_of_its_operands(name, form, expected):
    assert _linked(name, form) == [list(ROWS)[expected]]


@pytest.mark.parametrize(
    ("name", "form", "signature", "expected"),
    [
        ("DUP", "Vd.4S,rn", "int32x4_t vdupq_n_s32(int32_t value)", [17]),
        # A float argument is in a vector register, and no vector DUP has 1D.
        ("DUP", "Vd.4S,rn", "float32x4_t vdupq_n_f32(float32_t value)", [18]),
        ("DUP", "Vd.1D,Vn.D[1]", "int64x1_t vget_high_s64(int64x2_t a)", [19]),
        # clang and gcc compile the scalar conversion to "fcvtzs w0, s0".
        ("FCVTZS", "Sd,Sn", "int32_t vcvts_s32_f32(float32_t a)", [20, 21]),
        ("FCVTZS", "Vd.2S,Vn.2S", "int32x2_t vcvt_s32_f32(float32x2_t a)", [23]),
    ],
)
def test_a_reference_links_to_the_register_of_its_c_type(name, form, signature, expected):
    assert _linked(name, form, signature) == [list(ROWS)[index] for index in expected]


def test_a_reference_that_matches_no_form_keeps_all_forms():
    assert len(_linked("LD1", "Dd,Dn,Dm")) == sum(text.startswith("LD1 ") for text in ROWS)


def test_pseudocode_of_the_source_is_no_instruction():
    source = """[{"SIMD_ISA": ["Neon"], "name": "vmlaq_f64",
      "return_type": {"value": "float64x2_t"},
      "arguments": ["float64x2_t a", "float64x2_t b", "float64x2_t c"],
      "instructions": [{"preamble": "This intrinsic compiles to:", "list": [
        {"base_instruction": "RESULT[I]", "operands": "= a[i] + (b[i] * c[i]) for i = 0 to 1"}]}]}]"""

    (record,) = parse_arm_intrinsics_json_bundle({"intrinsics_json": source})

    assert record.instructions == []
    assert record.instruction_refs == []


def test_groups_and_links_of_the_source_stay():
    def group(operands):
        return {"preamble": "or:", "list": [{"base_instruction": "DUP", "operands": operands}]}

    item = {
        "name": "svdup_n_bf16_x",
        "return_type": {"value": "svbfloat16_t"},
        "SIMD_ISA": ["SVE"],
        "instructions": [group("Zresult.H,#imm"), group("Zresult.H,Wop")],
        "required_streaming_features": {"intro": 'See <a href="https://x.test/d/">features</a>.'},
    }
    (record,) = parse_arm_intrinsics_json_bundle({"intrinsics_json": json.dumps([item])})
    assert record.doc_sections["or:"] == "DUP Zresult.H,#imm\n\nDUP Zresult.H,Wop"
    assert "URL: https://x.test/d/" in record.doc_sections["Required streaming features"]
