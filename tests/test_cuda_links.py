"""Tests for the one PTX ref rule and the PTX row floor fallback."""

from __future__ import annotations

import contextlib
import json

from simdref import cli, queries
from simdref.ingest_catalog import link_records
from simdref.models import InstructionRecord, IntrinsicRecord
from simdref.ptx import pick_spelling


def _ptx_row() -> InstructionRecord:
    return InstructionRecord(
        mnemonic="zyx.sync.b32",
        form="d, p, a, b, membermask",
        summary="zyx.sync.b32 instruction.",
        architecture="ptx",
        isa=["PTX"],
        metadata={
            "qualifiers": json.dumps(
                {"mode": ["up", "down", "idx", "bfly"], "type": ["b32", "b64"]}
            ),
            "sm": "sm_70",
            "ptx_isa": "6.0, 7.0",
        },
        description={
            "Syntax": "zyx.sync.mode.type d, p, a, b, membermask;",
            "PTX ISA Notes": "zyx.sync introduced in PTX ISA version 6.0.",
            "Target ISA Notes": "zyx.sync requires sm_70 or higher.",
        },
        source="ptx-isa",
    )


def _cuda_row(refs: list[str]) -> IntrinsicRecord:
    return IntrinsicRecord(
        name="__zyx_sync_v1",
        signature="int __zyx_sync_v1(int)",
        description="",
        header="__clang_cuda_intrinsics.h",
        url="",
        architecture="cuda",
        isa=["CUDA"],
        instructions=list(refs),
        instruction_refs=[{"name": name, "form": "", "architecture": "ptx"} for name in refs],
        source="clang-cuda-headers",
    )


def test_concrete_spelling_resolves_to_the_template_row() -> None:
    row = _cuda_row(["zyx.sync.idx.b32"])
    ptx = _ptx_row()
    link_records([row], [ptx])
    assert row.instruction_refs[0]["resolution"] == "ptx-spelling"
    assert row.instruction_refs[0]["match_count"] == "1"
    assert row.instructions == [ptx.key]
    assert "__zyx_sync_v1" in ptx.linked_intrinsics


def test_unresolvable_ref_stays_unresolved() -> None:
    row = _cuda_row(["zyx.nosuchthing.b32"])
    link_records([row], [_ptx_row()])
    assert row.instruction_refs[0]["resolution"] == "unresolved"


def test_floors_come_from_the_linked_ptx_row() -> None:
    row = _cuda_row(["zyx.sync.idx.b32"])
    link_records([row], [_ptx_row()])
    assert row.metadata["min_sm"] == "sm_70"
    assert row.metadata["min_ptx"] == "6.0"
    assert row.metadata["min_sm_from"] == "ptx-row"
    assert row.metadata["min_ptx_from"] == "ptx-row"


def test_existing_floor_survives() -> None:
    row = _cuda_row(["zyx.sync.idx.b32"])
    row.metadata["min_sm"] = "sm_90"
    link_records([row], [_ptx_row()])
    assert row.metadata["min_sm"] == "sm_90"
    assert row.metadata.get("min_sm_from") != "ptx-row"


def _mov_row(mnemonic: str, form: str) -> InstructionRecord:
    return InstructionRecord(
        mnemonic=mnemonic,
        form=form,
        summary="",
        architecture="ptx",
        isa=["PTX"],
        metadata={"qualifiers": json.dumps({"type": [".u32", ".pred"]})},
        description={"Syntax": f"{mnemonic if '.' in mnemonic else 'mov.type'}  {form};"},
        source="ptx-isa",
    )


def _mov_rows() -> list[InstructionRecord]:
    return [
        _mov_row("mov", "d, a"),
        _mov_row("mov", "d, sreg"),
        _mov_row("mov.u32", "d, fname"),
    ]


def test_special_register_read_links_to_the_sreg_template() -> None:
    row = _cuda_row([])
    row.instruction_refs = [{"name": "mov.u32", "form": "d, %tid.x", "architecture": "ptx"}]
    link_records([row], _mov_rows())
    assert row.instructions == ["mov.u32 d, %tid.x"]
    assert row.instruction_refs[0]["key"] == "ptx:mov d, sreg"
    assert row.instruction_refs[0]["display_key"] == "mov.u32 d, %tid.x"


def test_mov_source_operand_picks_the_template() -> None:
    rows = _mov_rows()
    for operands, form in (
        ("%r1, %tid.x;", "d, sreg"),
        ("%r1, %pm3_64", "d, sreg"),
        ("%r1, %r2; // c", "d, a"),
        ("%r1, 5", "d, a"),
        ("d, WARP_SZ", "d, a"),
        ("", "d, a"),
        ("%r1, myfunc", "d, fname"),
    ):
        assert pick_spelling(rows, "mov.u32", operands).form == form, operands


def test_isa_query_passes_the_whole_operand_text(monkeypatch) -> None:
    monkeypatch.setattr(cli, "ensure_runtime", lambda: None)
    monkeypatch.setattr(cli, "open_db", lambda: contextlib.nullcontext())
    monkeypatch.setattr(cli, "load_instruction_from_db", lambda conn, query: None)
    monkeypatch.setattr(cli, "load_instructions_by_arch_from_db", lambda conn, arch: _mov_rows())
    hits = cli._find_instructions_fast("mov.u32 %r1, %tid.x;")
    assert [hit.form for hit in hits] == ["d, sreg"]


def test_scoped_qualifier_in_braces_resolves() -> None:
    row = InstructionRecord(
        mnemonic="zqp",
        form="p, a",
        summary="",
        architecture="ptx",
        isa=["PTX"],
        metadata={"qualifiers": json.dumps({"space": [".shared{::cta, ::cluster}"]})},
        description={"Syntax": "zqp.space  p, a;"},
        source="ptx-isa",
    )
    for spelling in ("zqp.shared", "zqp.shared::cta", "zqp.shared::cluster"):
        assert pick_spelling([row], spelling) is not None, spelling


def test_several_reads_of_one_instruction_list_it_once(monkeypatch) -> None:
    ptx = _mov_row("mov", "d, sreg")
    row = _cuda_row([])
    row.instruction_refs = [{"name": "mov.u32", "key": ptx.db_key}] * 2
    monkeypatch.setattr(queries, "load_instruction_from_db", lambda conn, key: ptx)
    assert queries.linked_instruction_records(None, row, conn=object()) == [ptx]
