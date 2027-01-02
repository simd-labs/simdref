"""An Arm row shows the syntax of the manual. Its key keeps the rule names."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import replace
from pathlib import Path

import pytest

from simdref import arm_docs
from simdref.arm_instructions import parse_arm_instruction_payload
from simdref.display import console
from simdref.ingest_catalog import link_records
from simdref.manpages import instruction_page
from simdref.models import Catalog, IntrinsicRecord, SourceVersion, title_mnemonic
from simdref.storage import build_sqlite


def _rule(name: str) -> dict:
    return {"_type": "Instruction.Symbols.RuleReference", "rule_id": name}


def _text(value: str) -> dict:
    return {"_type": "Instruction.Symbols.Literal", "value": value}


def _absent(condition: str) -> dict:
    """The variant of an optional part that prints nothing."""
    return {"symbols": [_rule(condition)]}


SPACE, COMMA = _rule("SPACE"), _rule("COMMA")

# Cut from the AARCHMRS release: the kinds of rule that its forms use.
RULES = {
    "SPACE": {"default": "  ", "pattern": "\\s+"},
    "COMMA": {"default": ", ", "pattern": "\\s*,\\s*"},
    "UInteger": {"symbols": {"symbols": [_rule("UInteger")]}},  # refers to itself
    "Vd": {"display": "<Vd>", "symbols": {"symbols": [_text("V"), _rule("UInteger")]}},
    "WnORWZR__2": {"display": "<Wn>", "choices": [{"symbols": [_rule("Xn")]}]},
    "Xn": {"display": "<Xn>", "symbols": {"symbols": [_text("X"), _rule("UInteger")]}},
    "XnSP__3": {"display": "<Xn|SP>", "choices": [{"symbols": [_rule("Xn")]}]},
    "imm__17": {"display": "<imm>", "symbols": {"symbols": [_rule("UInteger")]}},
    "absent": {"symbols": {"symbols": []}},
    "hash": {"display": "#", "choices": [{"symbols": [_text("#")]}, None]},
    "two": {"display": "2", "choices": [_absent("absent"), {"symbols": [_text("2")]}]},
    "Ta__3": {"display": "<Ta>", "choices": [{"symbols": [_text("8H")]}]},
    "optional_reg": {"choices": [_absent("absent"), {"symbols": [SPACE, _rule("Xn")]}]},
    "optional_imm": {
        "choices": [
            _absent("absent"),
            {"symbols": [COMMA, _rule("hash"), _rule("imm__17")]},
        ]
    },
    "optional_zero": {
        "display": "{, #0}",
        "choices": [_absent("absent"), {"symbols": [COMMA, _text("#0")]}],
    },
    "LSL_or_MSL": {"choices": [{"symbols": [_text("LSL")]}, {"symbols": [_text("MSL")]}]},
}


def _node(name: str, number: int, mnemonic: str, *symbols: dict) -> dict:
    return {
        "_type": "Instruction.Instruction",
        "name": name,
        "operation_id": name,
        "assembly": {"symbols": [_text(mnemonic), *symbols]},
        "encoding": {
            "_type": "Instruction.Encodeset",
            "width": 32,
            "values": [
                {
                    "_type": "Instruction.Encodeset.Bits",
                    "range": {"_type": "Range", "start": 24, "width": 8},
                    "value": {"_type": "Values.Value", "value": f"'{number:08b}'"},
                }
            ],
        },
    }


ADDRESS = [SPACE, _rule("Vd"), COMMA, _text("["), _rule("XnSP__3")]
IMMEDIATE = [_rule("hash"), _rule("imm__17")]
# Each node and its title.
TITLES = [
    (
        _node("umull", 1, "UMULL", _rule("two"), SPACE, _rule("Vd"), _text("."), _rule("Ta__3")),
        "UMULL{2} (<Vd>.<Ta>)",
    ),
    (_node("ret", 2, "RET", _rule("optional_reg")), "RET ({<Xn>})"),
    (
        _node("ldr", 3, "LDR", *ADDRESS, _rule("optional_imm"), _text("]")),
        "LDR (<Vd>, [<Xn|SP>{, #<imm>}])",
    ),
    (
        _node("ldr_post", 4, "LDR", *ADDRESS, _text("]"), COMMA, *IMMEDIATE),
        "LDR (<Vd>, [<Xn|SP>], #<imm>)",
    ),
    (
        _node("ldar", 5, "LDAR", *ADDRESS, _rule("optional_zero"), _text("]")),
        "LDAR (<Vd>, [<Xn|SP>{, #0}])",
    ),
    (
        _node("movi", 6, "MOVI", SPACE, _rule("Vd"), COMMA, _rule("LSL_or_MSL")),
        "MOVI (<Vd>, (LSL|MSL))",
    ),
    (_node("abs_a", 7, "ABS", SPACE, _rule("Vd"), COMMA, _rule("WnORWZR__2")), "ABS (<Vd>, <Wn>)"),
    (_node("nop", 8, "NOP"), "NOP"),
]
NODES = [node for node, _ in TITLES]
LDR, ABS = TITLES[2][1], TITLES[6][1]


def _records(nodes: list[dict], rules: dict | None = RULES) -> list:
    payload = {
        "instructions": [{"_type": "Instruction.InstructionSet", "name": "A64", "children": nodes}]
    }
    if rules is not None:
        payload["assembly_rules"] = rules
    return parse_arm_instruction_payload(json.dumps(payload))


@pytest.fixture
def catalog() -> Catalog:
    records = _records(NODES)
    intrinsics = [
        IntrinsicRecord(
            name=name,
            signature=f"int8x8_t {name}(int8x8_t a)",
            description="The text of the intrinsic.",
            header="arm_neon.h",
            architecture="arm",
            isa=["NEON"],
            instruction_refs=[{"name": mnemonic, "form": "", "architecture": "arm"}],
        )
        for name, mnemonic in (("vabs_x", "ABS"), ("vmull_x", "UMULL"))
    ]
    link_records(intrinsics, records)
    return Catalog(
        intrinsics=intrinsics,
        instructions=records,
        sources=[SourceVersion(source="t", version="t", fetched_at="2026-01-01", url="test://")],
        generated_at="2026-01-01",
    )


@pytest.fixture
def conn(catalog, tmp_path: Path):
    build_sqlite(catalog, tmp_path / "catalog.db")
    conn = sqlite3.connect(tmp_path / "catalog.db")
    conn.row_factory = sqlite3.Row
    yield conn
    conn.close()


def test_title_is_the_syntax_of_the_manual(catalog):
    assert [item.title for item in catalog.instructions] == [title for _, title in TITLES]


def test_key_and_form_keep_the_rule_names():
    plain = [(item.key, item.form) for item in _records(NODES, rules=None)]
    ruled = [(item.key, item.form) for item in _records(NODES)]
    assert ruled == plain
    assert "<XNSP__3>" in ruled[2][0]


def test_payload_without_rules_shows_the_key():
    assert all(item.title == item.key for item in _records(NODES, rules=None))


def test_two_encodings_with_one_text_get_two_titles():
    twin = _node("abs_b", 9, "ABS", SPACE, _rule("Vd"), COMMA, _text("<Wn>"))
    titles = [item.title for item in _records([NODES[6], twin])]
    assert titles == [ABS, f"{ABS} [abs_b]"]


def test_alias_has_its_title():
    alias = _node("mov_a", 0, "MOV", SPACE, _rule("Vd"), COMMA, _rule("WnORWZR__2"))
    alias["_type"] = "Instruction.InstructionAlias"
    records = _records([NODES[6] | {"children": [alias]}])
    assert [item.title for item in records] == ["MOV (<Vd>, <Wn>)", ABS]


def test_unknown_rule_is_an_error():
    with pytest.raises(KeyError):
        _records([_node("abs_c", 11, "ABS", SPACE, _rule("no_such_rule"))])


def test_intrinsic_names_the_title(catalog):
    intrinsic = catalog.intrinsics[0]
    assert intrinsic.instructions == [ABS]
    ref = intrinsic.instruction_refs[0]
    assert ref["display_key"] == ABS
    assert ref["key"] == next(i.db_key for i in catalog.instructions if i.mnemonic == "ABS")


def test_each_condition_of_a_branch_has_its_title():
    branch = _node("b_cond", 10, "B", _text("."), _rule("Vd"), SPACE, _rule("imm__17"))
    branch["operation_id"] = "B_cond"
    titles = [item.title for item in _records([branch])]
    assert len(titles) >= 16 and "B.EQ (<label>)" in titles
    assert all(title.endswith(" (<label>)") for title in titles)


def test_outputs_of_an_intrinsic_name_the_title(conn):
    from simdref.cli import _render_manpage
    from simdref.lsp import _hover_markdown
    from simdref.storage import load_intrinsic_from_db
    from simdref.tui import SimdrefApp

    # Markdown hides "<Vd>" outside code marks.
    assert f"Instructions: `{ABS}`" in _hover_markdown(conn, "vabs_x")
    page = _render_manpage(conn, "vabs_x")
    assert page.count(ABS) == 3  # instructions, timing, see also
    app = SimdrefApp(initial_view="annotate")
    entries = app._related_instruction_entries(load_intrinsic_from_db(conn, "vabs_x"), conn)
    assert [text.split("  ")[0] for _, _, text in entries] == [ABS]


def test_search_row_of_an_intrinsic_has_the_summary_of_its_instruction(catalog, conn):
    umull = catalog.instructions[0]
    row = conn.execute("SELECT summary FROM intrinsics_fts WHERE name = 'vmull_x'").fetchone()
    assert row["summary"] == umull.summary != "The text of the intrinsic."


def test_outputs_of_a_row_name_the_title(catalog, conn):
    from simdref.cli import _llm_instruction_payload
    from simdref.display import render_instruction
    from simdref.search import search_records
    from simdref.tui import SimdrefApp

    umull, ldr = catalog.instructions[0], catalog.instructions[2]
    assert _llm_instruction_payload(ldr)["query"] == LDR
    assert search_records([], [ldr], "ldr")[0].title == LDR
    # An operand of the title ranks its row above a row with a shorter title.
    other = replace(umull, form="D", metadata={})
    hits = search_records([], [other, umull], "umull <vd>")
    assert [hit.title for hit in hits] == [umull.title, other.title]
    with console.capture() as capture:
        render_instruction(catalog, ldr)
        for entry in SimdrefApp(initial_view="annotate")._build_instruction_payload(ldr, conn):
            for part in entry[1:]:
                console.print(part, markup=False)
    output = capture.get()
    assert output.count(LDR) >= 3 and "XNSP__3" not in output.upper()


def test_man_page_names_the_title(catalog):
    assert TITLES[0][1] in instruction_page(catalog.instructions[0])


@pytest.mark.parametrize("title", [title for _, title in TITLES if title != "NOP"])
def test_each_title_finds_its_row(conn, monkeypatch, title):
    import contextlib

    from simdref import cli
    from simdref.tui import _fts_search

    monkeypatch.setattr(cli, "ensure_runtime", lambda: None)
    monkeypatch.setattr(cli, "open_db", lambda: contextlib.nullcontext(conn))
    for query in (title, title.lower()):
        assert [item.title for item in cli._find_instructions_fast(query)] == [title]
    bare = title.replace(" (", " ").removesuffix(")")
    assert title in [item.title for item in cli._find_instructions_fast(bare)]
    first = _fts_search(conn, title, set())[0]
    assert (first.kind, first.title) == ("instruction", title)


@pytest.mark.parametrize(
    ("title", "mnemonic"),
    [
        ("UMULL{2} (<Vd>.<Ta>)", "UMULL"),
        ("BFMLAL<bt> (<Vd>.4S)", "BFMLAL"),
        ("BC.<cond> (<label>)", "BC"),
        ("VADDPS (YMM, YMM, YMM)", "VADDPS"),
        ("add.s32 d, a, b", "add.s32"),
        ("", ""),
    ],
)
def test_title_mnemonic(title, mnemonic):
    assert title_mnemonic(title) == mnemonic


def _has(name: str) -> dict:
    return {
        "_type": "AST.Function",
        "name": "IsFeatureImplemented",
        "arguments": [{"_type": "AST.Identifier", "value": name}],
    }


# Two clauses: the first fixes bits 31:24 to 3 (the LDR node), the second to 4.
SAIL = "\n".join(
    f"""function decode_ldr_aarch64_{name} (Rd) = {{
    execute_{name}(Rd)
}}

function execute_{name} (d) = {{
    ()
}}

function clause __DecodeA64 ((pc, ([{bits}, {", ".join(["_"] * 24)}] as op))) = {{
    decode_{"ldr_aarch64_" + name}(Rd)
}}
"""
    for name, bits in (
        ("mine", "bitzero, " * 6 + "bitone, bitone"),
        ("other", "bitzero, " * 5 + "bitone, bitzero, bitzero"),
    )
)


def test_row_has_the_encoding_operands_features_and_operation(tmp_path, monkeypatch):
    sail = tmp_path / "instrs64.sail"
    sail.write_text(SAIL, encoding="utf-8")
    monkeypatch.setattr(arm_docs, "LOCAL_ARM_SAIL_FILES", [sail])
    node = _node("ldr", 3, "LDR", SPACE, _rule("Vd"), COMMA, _rule("Ta__3"))
    node["condition"] = _has("FEAT_FP")
    node["encoding"]["values"].append(
        {"name": "Rd", "range": {"start": 0, "width": 5}, "value": {"value": "'xxxxx'"}}
    )
    node["_meta"] = {"encoded_in": {"<Vd>": [{"value": "Rd"}], "<Ta>": [{"value": "Rd"}]}}
    sections = _records([node])[0].description
    assert sections["Encoding"] == "31:24  00000011\n4:0    Rd"
    assert sections["Operands"] == "<Vd>: Encoded in Rd.\n<Ta>: 8H. Encoded in Rd."
    assert sections["Required features"] == "FEAT_FP"
    assert "BSD 3-Clause Clear" in sections["Operation"]
    assert "function execute_mine" in sections["Operation"]
    assert "execute_other" not in sections["Operation"]
    node["condition"] = _has("FEAT_SVE2p2")
    assert "Operation" not in _records([node])[0].description
