"""simdref#65: the runtime latency pick (M6, M7, M15).

Fixture rows copy the stored uops.info latency pairs and operand flags of
the catalog rows the issue names. llvm-mca-23 gives the expected figure.
"""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from simdref import annotate as annotate_mod
from simdref import cli, lsp, perf, queries
from simdref.annotate import (
    AnnotateOptions,
    _drop_rows,
    aggregate_perf,
    annotate_stream,
    arch_latency,
    format_annotation,
    parse_asm_line,
)
from simdref.display import measurement_rows
from simdref.models import InstructionRecord, IntrinsicRecord


class _FakeConn:
    pass


def _record(key, operands, arch, latencies, measurement=None):
    mnemonic = key.split(" ", 1)[0]
    return InstructionRecord(
        mnemonic=mnemonic,
        form=key,
        summary="",
        architecture="x86",
        isa=["BASE"],
        operand_details=operands,
        arch_details={
            arch: {"measurement": measurement or {"TP_loop": "0.50"}, "latencies": latencies}
        },
    )


def _reg(idx, r=True, w=False):
    op = {"idx": str(idx), "type": "reg"}
    if r:
        op["r"] = "1"
    if w:
        op["w"] = "1"
    return op


def _annotate_json(monkeypatch, record, line, arch):
    monkeypatch.setattr(annotate_mod, "lookup", lambda mnemonic, conn, isa=None: [record])
    opts = AnnotateOptions(arch=arch, isa="x86", fmt="json", docs=False)
    out = "".join(annotate_stream([f"\t{line}\n"], opts=opts, conn=_FakeConn()))
    return json.loads(out)[0]


# ADD (R64, M64) on SKL: reg->reg 1, mem->reg cycles_mem 3 (upper bound) and
# cycles_addr 6. llvm-mca-23 -mcpu=skylake: addq (%rax), %rbx latency 6.
ADD_R64_M64_SKL = _record(
    "ADD (R64, M64)",
    [
        _reg(1, w=True),
        {"idx": "2", "type": "mem", "r": "1"},
        {"idx": "3", "type": "flags", "w": "1"},
    ],
    "SKL",
    [
        {"start_op": "1", "target_op": "1", "cycles": "1"},
        {"start_op": "1", "target_op": "3", "cycles": "1"},
        {
            "start_op": "2",
            "target_op": "1",
            "cycles_mem": "3",
            "cycles_mem_is_upper_bound": "1",
            "cycles_addr": "6",
        },
    ],
)


def test_m6_memory_line_shows_the_memory_path(monkeypatch):
    rec = _annotate_json(monkeypatch, ADD_R64_M64_SKL, "add (%rax),%rbx", "SKL")
    assert rec["latency"] == 6.0
    assert "lat=6.0c" in rec["annotation"]
    assert "latency_min" not in rec


# POPCNT (R64, R64) on ICL: the pair from the write-only destination stores
# 0. llvm-mca-23 -mcpu=icelake-client: popcntq latency 3.
POPCNT_R64_R64_ICL = _record(
    "POPCNT (R64, R64)",
    [_reg(1, r=False, w=True), _reg(2), {"idx": "3", "type": "flags", "w": "1"}],
    "ICL",
    [
        {"start_op": "1", "target_op": "1", "cycles": "0"},
        {"start_op": "1", "target_op": "3", "cycles": "0"},
        {"start_op": "2", "target_op": "1", "cycles": "3"},
    ],
)


def test_m7_write_only_destination_pair_is_skipped():
    assert arch_latency(POPCNT_R64_R64_ICL, "ICL") == 3.0


@pytest.mark.parametrize(("record", "latency"), [(ADD_R64_M64_SKL, 6.0), (POPCNT_R64_R64_ICL, 3.0)])
def test_average_and_best_use_the_latency_of_the_pinned_row(record, latency):
    (core,) = record.arch_details
    assert annotate_mod.arch_perf(record, core)[0] == latency
    assert aggregate_perf(record).latency == latency
    best, _ = perf.variant_perf_summary(record.arch_details, None, record.operand_details)
    assert float(best) == latency
    assert cli._llm_instruction_payload(record)["lat"] == best


# VCVTSI2SS (XMM, XMM, R32) on ZEN4: xmm pair 0, r32 pair 8 (upper bound).
def test_m7_zero_pair_beside_a_real_pair_does_not_win():
    rec = _record(
        "VCVTSI2SS (XMM, XMM, R32)",
        [_reg(1, r=False, w=True), _reg(2), _reg(3)],
        "ZEN4",
        [
            {"start_op": "2", "target_op": "1", "cycles": "0"},
            {"start_op": "3", "target_op": "1", "cycles": "8", "cycles_is_upper_bound": "1"},
        ],
    )
    assert arch_latency(rec, "ZEN4") == 8.0


# ADD (R64, I8) on ADL-P: register pair 0, flags pair 1, uops 0 in the source.
# A chain of addq $8, %rcx runs at 0.17 cycles each on a Core Ultra 7 155H P-core.
def test_m7_add_immediate_shows_the_register_result():
    rec = _record(
        "ADD (R64, I8)",
        [
            _reg(1, w=True),
            {"idx": "2", "type": "imm", "r": "1"},
            {"idx": "3", "type": "flags", "w": "1"},
        ],
        "ADL-P",
        [
            {"start_op": "1", "target_op": "1", "cycles": "0"},
            {"start_op": "1", "target_op": "3", "cycles": "1"},
        ],
        measurement={"TP_loop": "0.20", "uops": "0"},
    )
    out = format_annotation(
        rec, performance=True, docs=False, arch="ADL-P", agg="avg", include_modeled=False
    )
    assert out.startswith("lat=0.0c cpi=0.20 uops=0 ")


# uops.info pairs of SHL (R64, CL) on ZEN4 and of TEST (R64, R64), which writes flags only.
def test_the_flags_count_only_when_they_are_the_only_result():
    flags = {"idx": "3", "type": "flags", "w": "1"}
    register = {"start_op": "1", "target_op": "1", "cycles": "1"}
    late_flags = {"start_op": "1", "target_op": "3", "cycles": "16"}
    shl = _record(
        "SHL (R64, CL)", [_reg(1, w=True), _reg(2), flags], "ZEN4", [register, late_flags]
    )
    assert arch_latency(shl, "ZEN4") == 1.0
    assert measurement_rows(shl)[0]["latency"] == "1"
    test = _record("TEST (R64, R64)", [_reg(1), _reg(2), flags], "ZEN4", [late_flags])
    assert arch_latency(test, "ZEN4") == 16.0


# DIV (R64) on SKL stores five min-max pairs: 35-90, 34-88, 32-87, 5-75, 5-73.
DIV_R64_SKL = _record(
    "DIV (R64)",
    [_reg(1), _reg(2, w=True), _reg(3, w=True), {"idx": "4", "type": "flags", "w": "1"}],
    "SKL",
    [
        {"start_op": "1", "target_op": "2", "min_cycles": "35", "max_cycles": "90"},
        {"start_op": "1", "target_op": "3", "min_cycles": "34", "max_cycles": "88"},
        {"start_op": "2", "target_op": "2", "min_cycles": "32", "max_cycles": "87"},
        {"start_op": "3", "target_op": "2", "min_cycles": "5", "max_cycles": "75"},
        {"start_op": "3", "target_op": "3", "min_cycles": "5", "max_cycles": "73"},
    ],
    measurement={"TP_loop": "21.06", "uops": "33", "uops_MS": "32"},
)


def test_m15_stored_range_is_shown_and_kept_in_json(monkeypatch):
    rec = _annotate_json(monkeypatch, DIV_R64_SKL, "div %rbx", "SKL")
    assert "lat=5.0-90.0c" in rec["annotation"]
    assert rec["latency"] == 90.0
    assert (rec["latency_min"], rec["latency_max"]) == (5.0, 90.0)


def test_hover_row_and_annotate_agree():
    # The hover perf table reads measurement_rows; annotate reads arch_latency.
    for record, arch, text in (
        (ADD_R64_M64_SKL, "SKL", "6"),
        (POPCNT_R64_R64_ICL, "ICL", "3"),
        (DIV_R64_SKL, "SKL", "5-90"),
    ):
        row = measurement_rows(record)[0]
        assert row["latency"] == text
        assert arch_latency(record, arch) == float(text.split("-")[-1])


# KMOVQ (M64, K): the only pair starts at the write-only memory operand
# and stores cycles_addr 5. The address path counts as read-start, so the
# row keeps 5, never 0 or None.
def test_no_read_start_pair_keeps_the_stored_value():
    rec = _record(
        "KMOVQ (M64, K)",
        [{"idx": "1", "type": "mem", "w": "1"}, _reg(2)],
        "SKL",
        [{"start_op": "1", "target_op": "1", "cycles_addr": "5"}],
    )
    assert arch_latency(rec, "SKL") == 5.0
    assert measurement_rows(rec)[0]["latency"] == "5"


# STOSW (M16) on SKL: operand 1 is the write-only memory operand. The pair
# from it stores cycles_addr 6 (the base register is always read), the read
# pair stores 0. llvm-mca-23 -mcpu=skylake: stosw latency 6.
STOSW_M16_SKL = _record(
    "STOS (M16)",
    [{"idx": "1", "type": "mem", "w": "1"}, _reg(2), _reg(3)],
    "SKL",
    [
        {"start_op": "1", "target_op": "3", "cycles_addr": "6"},
        {"start_op": "2", "target_op": "3", "cycles": "0"},
    ],
)


def test_store_address_pair_counts_as_read_start(monkeypatch):
    assert arch_latency(STOSW_M16_SKL, "SKL") == 6.0
    assert measurement_rows(STOSW_M16_SKL)[0]["latency"] == "6"
    rec = _annotate_json(monkeypatch, STOSW_M16_SKL, "stosw %ax,(%rdi)", "SKL")
    assert rec["latency"] == 6.0
    assert "lat=6.0c" in rec["annotation"]


# VADDPD (YMM, YMM, M256) and VMOVUPD (M256, YMM) on ZEN4. The loop-carried
# path of the add is 3 cycles; the store has no register result.
VADDPD_M256_ZEN4 = _record(
    "VADDPD (YMM, YMM, M256)",
    [_reg(1, r=False, w=True), _reg(2), {"idx": "3", "type": "mem", "r": "1"}],
    "ZEN4",
    [
        {"start_op": "2", "target_op": "1", "cycles": "3"},
        {"start_op": "3", "target_op": "1", "cycles_addr": "11", "cycles_mem": "12"},
    ],
)
VMOVUPD_M256_ZEN4 = _record(
    "VMOVUPD (M256, YMM)",
    [{"idx": "1", "type": "mem", "w": "1"}, _reg(2)],
    "ZEN4",
    [
        {"start_op": "1", "target_op": "1", "cycles_addr": "11"},
        {"start_op": "2", "target_op": "1", "cycles": "9"},
    ],
)


def test_load_form_names_the_register_latency(monkeypatch):
    rec = _annotate_json(monkeypatch, VADDPD_M256_ZEN4, "vaddpd (%rax),%ymm1,%ymm0", "ZEN4")
    assert rec["annotation"].startswith("lat=12.0c (reg 3.0c) cpi=0.50 ")
    assert (rec["latency"], rec["latency_register"]) == (12.0, 3.0)
    assert "latency_store_forward" not in rec


def test_store_form_names_the_store_forward(monkeypatch):
    rec = _annotate_json(monkeypatch, VMOVUPD_M256_ZEN4, "vmovupd %ymm0,(%rax)", "ZEN4")
    assert rec["annotation"].startswith("lat=11.0c (store forward) cpi=0.50 ")
    assert (rec["latency"], rec["latency_store_forward"]) == (11.0, True)
    assert "latency_register" not in rec


def test_latency_path_text_is_replaced_on_a_rerun():
    for record in (VADDPD_M256_ZEN4, VMOVUPD_M256_ZEN4):
        row = format_annotation(
            record, performance=True, docs=False, arch="ZEN4", agg="avg", include_modeled=False
        )
        assert _drop_rows(f"\tinsn   # {row}") == "\tinsn"


# FDIV (Vd.T, Vn.T, Vm.T) on Neoverse V2 is one form for .2s (10c), .4s and
# .2d (15c). llvm-mca-23 -mcpu=neoverse-v2: rthroughput 2.5, 5 and 7.
FDIV_V2 = replace(
    _record("FDIV (Vd.T, Vn.T, Vm.T)", [], "neoverse-v2", []),
    architecture="arm",
    arch_details={
        "neoverse-v2": {
            "measurement": {"TP_loop": "2.5-7"},
            "latencies": [{"cycles": "10-15"}],
            "source": "llvm-mca",
            "source_kind": "modeled",
        }
    },
)


def test_a_form_range_reaches_each_reader(monkeypatch, capsys):
    monkeypatch.setattr(annotate_mod, "lookup", lambda mnemonic, conn, isa=None: [FDIV_V2])
    monkeypatch.setattr(annotate_mod, "identity_keys", lambda texts, *_, **__: ["k"] * len(texts))
    monkeypatch.setattr(annotate_mod, "load_instruction_from_db", lambda *_: FDIV_V2)
    text = "lat=10.0-15.0c cpi=2.50-7.0 [neoverse-v2, modeled (llvm-mca)]"
    opts = AnnotateOptions(arch="neoverse-v2", isa="arm", fmt="json", docs=False)
    rec = json.loads(
        "".join(annotate_stream(["\tfdiv v0.2d, v1.2d, v2.2d\n"], opts=opts, conn=_FakeConn()))
    )[0]
    assert rec["annotation"] == text
    # A reader that knows no range gets the slowest value.
    assert (rec["cpi"], rec["cpi_min"], rec["cpi_max"]) == (7.0, 2.5, 7.0)
    assert (rec["latency"], rec["latency_min"], rec["latency_max"]) == (15.0, 10.0, 15.0)
    assert _drop_rows(f"\tinsn   # {text}") == "\tinsn"
    summary = aggregate_perf(FDIV_V2, mode="avg", include_modeled=True)
    assert summary.cpi == 7.0
    llm = cli._llm_timing(FDIV_V2.arch_details, None, FDIV_V2.operand_details)["neoverse-v2"]
    assert (llm["lat"], llm["cpi"]) == (15.0, 7.0)

    monkeypatch.setattr(cli, "ensure_runtime", lambda: None)
    cli._print_non_interactive_summary("fdiv", records=[FDIV_V2], arch="neoverse-v2")
    out = capsys.readouterr().out
    assert "[neoverse-v2, modeled (llvm-mca)]: lat=10.0-15.0c cpi=2.50-7.0 ports=-" in out


def test_an_intrinsic_takes_the_low_end_of_a_range(monkeypatch):
    monkeypatch.setattr(queries, "linked_instruction_records", lambda *_, **__: [FDIV_V2])
    assert queries.intrinsic_perf_summary_runtime(None, None, {}) == ("10", "2.50")


@pytest.mark.parametrize(
    ("pairs", "expected"),
    [
        ([("variable", "-")], ("variable", "-")),
        ([("ucode", "72.5"), ("3.0-5.0", "ucode")], ("3", "72.50")),
        ([("-", "-"), ("", "")], ("-", "-")),
    ],
)
def test_an_intrinsic_with_a_word_for_its_latency(monkeypatch, pairs, expected):
    rows = iter(pairs)
    monkeypatch.setattr(
        queries, "linked_instruction_records", lambda *_, **__: [FDIV_V2] * len(pairs)
    )
    monkeypatch.setattr(queries, "variant_perf_summary", lambda *_: next(rows))
    assert queries.intrinsic_perf_summary_runtime(None, None, {}) == expected


def test_hover_of_an_intrinsic_with_a_word_for_its_latency(monkeypatch):
    # RDRAND has "variable" on some cores and no number on the others.
    rdrand = _record("RDRAND (R32)", [_reg(1, r=False, w=True)], "ZEN2", [{"cycles": "variable"}])
    intrinsic = IntrinsicRecord(name="_rdrand32_step", signature="", description="", header="")
    monkeypatch.setattr(lsp, "load_intrinsic_from_db", lambda *_: intrinsic)
    monkeypatch.setattr(queries, "linked_instruction_records", lambda *_, **__: [rdrand])
    body = lsp._hover_markdown(None, "_rdrand32_step")
    assert "Performance: best latency variable cycles, best cycle/instr 0.50" in body


# XOR (R32, R32) on SKX: uops.info times "xor eax, eax" apart in *_same_reg.
XOR_R32_R32_SKX = _record(
    "XOR (R32, R32)",
    [_reg(1, w=True), _reg(2)],
    "SKX",
    [
        {"start_op": "1", "target_op": "1", "cycles": "1", "cycles_same_reg": "0"},
        {"start_op": "2", "target_op": "1", "cycles": "1", "cycles_same_reg": "0"},
    ],
    measurement={
        "TP_loop": "0.25",
        "TP_loop_same_reg": "0.20",
        "uops": "1",
        "uops_same_reg": "0",
        "ports": "1*p0156",
    },
)


def test_zero_idiom_uses_the_same_register_timing(monkeypatch):
    rec = _annotate_json(monkeypatch, XOR_R32_R32_SKX, "xor %eax,%eax", "SKX")
    assert (rec["latency"], rec["cpi"], rec["uops"], rec["ports"]) == (0.0, 0.2, 0, None)
    rec = _annotate_json(monkeypatch, XOR_R32_R32_SKX, "xor %ebx,%eax", "SKX")
    assert (rec["latency"], rec["cpi"], rec["uops"]) == (1.0, 0.25, 1)
    assert rec["ports"] == ["1*p0156"]


def test_one_source_register_ignores_the_destination():
    same = annotate_mod._one_source_register
    assert same("%xmm1, %xmm1, %xmm0") and same("xmm0, xmm1, xmm1") and same("k1{k2}, zmm3, zmm3")
    assert not same("%xmm1, %xmm0, %xmm0") and not same("xmm0, xmm0, xmm1")


def test_a_block_comment_is_no_operand():
    line = parse_asm_line("\txorl %eax, %eax /* a, b */")
    assert line.operands == "%eax, %eax"
    assert parse_asm_line("\tadd x0, x1, #1 /* a */").operands == "x0, x1, #1"


def test_a_row_is_formatted_once_for_each_operand_case(monkeypatch):
    calls = []
    real = annotate_mod._row_fields
    monkeypatch.setattr(annotate_mod, "_row_fields", lambda *a: calls.append(1) or real(*a))
    monkeypatch.setattr(annotate_mod, "identity_keys", lambda texts, *_, **__: ["k"] * len(texts))
    monkeypatch.setattr(annotate_mod, "load_instruction_from_db", lambda *_: XOR_R32_R32_SKX)
    lines = ["\txor %eax,%eax\n", "\txor %ebx,%eax\n"] * 3
    opts = AnnotateOptions(arch="SKX", isa="x86", fmt="json", docs=False)
    records = json.loads("".join(annotate_stream(lines, opts=opts, conn=_FakeConn())))
    assert [rec["latency"] for rec in records] == [0.0, 1.0] * 3
    assert len(calls) == 2


# The count of a shift waits longer than the value (ADL-P VPSLLQ: 1 and 4).
VPSLLQ_ADL = _record(
    "VPSLLQ (YMM, YMM, XMM)",
    [_reg(1, r=False, w=True), _reg(2), _reg(3)],
    "ADL-P",
    [
        {"start_op": "1", "target_op": "1", "cycles": "0"},
        {"start_op": "2", "target_op": "1", "cycles": "1"},
        {"start_op": "3", "target_op": "1", "cycles": "4"},
    ],
)


def _vpsllq_bound(**cycles):
    """VPSLLQ_ADL with *cycles* as upper bounds for its value operand."""
    row = VPSLLQ_ADL.arch_details["ADL-P"]
    flags = {f"{key}_is_upper_bound": "1" for key in cycles}
    bound = {"start_op": "2", "target_op": "1", **cycles, **flags}
    latencies = [bound if lat["start_op"] == "2" else lat for lat in row["latencies"]]
    return replace(VPSLLQ_ADL, arch_details={"ADL-P": row | {"latencies": latencies}})


_FLAGS_RW = {"idx": "3", "type": "flags", "r": "1", "w": "1"}
ADC_R64 = _record(
    "ADC (R64, R64)",
    [_reg(1, w=True), _reg(2), _FLAGS_RW],
    "SKL",
    [
        {"start_op": "1", "target_op": "1", "cycles": "1"},
        {"start_op": "1", "target_op": "3", "cycles": "9"},
        {"start_op": "2", "target_op": "1", "cycles": "3"},
        {"start_op": "3", "target_op": "1", "cycles": "2"},
    ],
)
MASKED_ZMM = _record(
    "VPADDD (ZMM, K, ZMM, ZMM)",
    [_reg(1, r=False, w=True), _reg(2), _reg(3), _reg(4)],
    "SKX",
    [
        {"start_op": str(i), "target_op": "1", "cycles": c}
        for i, c in ((2, "4"), (3, "3"), (4, "2"))
    ],
)


def _implicit(idx, width=""):
    return _reg(idx) | {"suppressed": "1", "width": width}


PBLENDVB = _record(
    "PBLENDVB (XMM, XMM)",
    [_reg(1, w=True), _reg(2), _implicit(3, "128")],
    "SKL",
    [
        {"start_op": str(i), "target_op": "1", "cycles": c}
        for i, c in ((1, "2"), (2, "2"), (3, "1"))
    ],
)
DIV_R32 = _record(
    "DIV (R32)",
    [_reg(1), _implicit(2) | {"w": "1"}, _implicit(3) | {"w": "1"}],
    "SKL",
    [
        {"start_op": str(i), "target_op": "2", "cycles": c}
        for i, c in ((1, "9"), (2, "7"), (3, "5"))
    ],
)
ADD_LOAD = _record(
    "ADD (R64, M64)",
    [_reg(1, w=True), {"idx": "2", "type": "mem", "r": "1"}, _FLAGS_RW],
    "SKL",
    [
        {"start_op": "1", "target_op": "1", "cycles": "1"},
        {"start_op": "2", "target_op": "1", "cycles_addr": "6"},
        {"start_op": "3", "target_op": "1", "cycles": "2"},
    ],
)


@pytest.mark.parametrize(
    ("record", "line", "text", "named"),
    [
        (VPSLLQ_ADL, "vpsllq %xmm1,%ymm2,%ymm3", "4.0c (ymm2 1.0c)", {"ymm2": 1.0}),
        (VPSLLQ_ADL, "vpsllq ymm3, ymm2, xmm1", "4.0c (ymm2 1.0c)", {"ymm2": 1.0}),
        (VPSLLQ_ADL, "vpsllq %xmm1,%ymm2,%ymm3 /* , */", "4.0c (ymm2 1.0c)", {"ymm2": 1.0}),
        # "at most 1" and "2 to at most 3" are no times.
        (_vpsllq_bound(cycles="1"), "vpsllq %xmm1,%ymm2,%ymm3", "4.0c", None),
        (
            _vpsllq_bound(min_cycles="2", max_cycles="3"),
            "vpsllq %xmm1,%ymm2,%ymm3",
            "2.0-4.0c",
            None,
        ),
        # One register in two sources waits for the larger value.
        (VPSLLQ_ADL, "vpsllq %xmm1,%ymm1,%ymm3", "4.0c", None),
        # The line does not fit the form: no name.
        (VPSLLQ_ADL, "vpsllq %eax,%ymm2,%ymm3", "4.0c", None),
        (VPSLLQ_ADL, "vpsllq %ymm1,%ymm2,%ymm3", "4.0c", None),
        # A pair that ends at the flags does not count (9c).
        (ADC_R64, "adc %rbx,%rax", "3.0c (rax 1.0c, flags 2.0c)", {"rax": 1.0, "flags": 2.0}),
        (
            MASKED_ZMM,
            "vpaddd %zmm1,%zmm2,%zmm3{%k1}{z}",
            "4.0c (zmm2 3.0c, zmm1 2.0c)",
            {"zmm2": 3.0, "zmm1": 2.0},
        ),
        (PBLENDVB, "pblendvb %xmm1,%xmm2", "2.0c (xmm0 1.0c)", {"xmm0": 1.0}),
        (PBLENDVB, "pblendvb %xmm0,%xmm1,%xmm2", "2.0c (xmm0 1.0c)", {"xmm0": 1.0}),
        (DIV_R32, "divl %ecx", "9.0c (eax 7.0c, edx 5.0c)", {"eax": 7.0, "edx": 5.0}),
        (DIV_R32, "divl %edx", "9.0c (eax 7.0c)", {"eax": 7.0}),
        # The register sources of a load differ, so they replace "reg".
        (ADD_LOAD, "add (%rbx),%rax", "6.0c (rax 1.0c, flags 2.0c)", {"rax": 1.0, "flags": 2.0}),
        # An address register waits for the load.
        (ADD_LOAD, "add (%rax),%rax", "6.0c (flags 2.0c)", {"flags": 2.0}),
    ],
)
def test_the_row_names_the_sources_that_wait_less(monkeypatch, record, line, text, named):
    arch = next(iter(record.arch_details))
    rec = _annotate_json(monkeypatch, record, line, arch)
    assert rec["annotation"].partition(" cpi=")[0] == f"lat={text}"
    assert rec.get("latency_operands") == named
    assert _drop_rows(f"\tinsn   # mine   # {rec['annotation']}") == "\tinsn   # mine"


def test_the_names_follow_each_line_of_a_cached_row(monkeypatch):
    monkeypatch.setattr(annotate_mod, "identity_keys", lambda texts, *_, **__: ["k"] * len(texts))
    monkeypatch.setattr(annotate_mod, "load_instruction_from_db", lambda *_: VPSLLQ_ADL)
    lines = ["\tvpsllq %xmm1,%ymm2,%ymm3\n", "\tvpsllq %xmm1,%ymm4,%ymm3\n"]
    opts = AnnotateOptions(arch="ADL-P", isa="x86", fmt="json", docs=False)
    records = json.loads("".join(annotate_stream(lines, opts=opts, conn=_FakeConn())))
    assert [rec["latency_operands"] for rec in records] == [{"ymm2": 1.0}, {"ymm4": 1.0}]


def _on_archs(record, **pairs):
    """*record* with one row per arch: ``{start_op: cycles}``, or a form latency."""
    rows = {
        arch: {
            "measurement": {"TP_loop": "1"},
            "latencies": [{"cycles": values}]
            if isinstance(values, str)
            else [{"start_op": s, "target_op": "1", "cycles": c} for s, c in values.items()],
        }
        for arch, values in pairs.items()
    }
    return replace(record, arch_details=rows)


@pytest.mark.parametrize(
    ("agg", "text"),
    [
        ("avg", "6.0c (ymm2 2.0c)"),
        ("median", "6.0c (ymm2 2.0c)"),
        ("best", "4.0c (ymm2 1.0c)"),
        ("worst", "8.0c (ymm2 3.0c)"),
    ],
)
def test_operand_values_use_the_mode_of_the_headline(monkeypatch, agg, text):
    record = _on_archs(VPSLLQ_ADL, SKL={"2": "1", "3": "4"}, ICL={"2": "3", "3": "8"})
    monkeypatch.setattr(annotate_mod, "lookup", lambda *_, **__: [record])
    opts = AnnotateOptions(isa="x86", fmt="json", docs=False, agg=agg)
    lines = ["\tvpsllq %xmm1,%ymm2,%ymm3\n"]
    rec = json.loads("".join(annotate_stream(lines, opts=opts, conn=_FakeConn())))[0]
    assert rec["annotation"].partition(" cpi=")[0] == f"lat={text}"


@pytest.mark.parametrize(
    ("record", "line", "text", "register"),
    [
        # One arch gives the form latency only: its operands are not known.
        (
            _on_archs(VPSLLQ_ADL, SKL={"2": "1", "3": "4"}, ZEN1="4"),
            "vpsllq %xmm1,%ymm2,%ymm3",
            "4.0c",
            None,
        ),
        (
            _on_archs(VADDPD_M256_ZEN4, SKL={"2": "3", "3": "11"}, ZEN4={"2": "5", "3": "13"}),
            "vaddpd (%rax),%ymm1,%ymm0",
            "12.0c (reg 4.0c)",
            4.0,
        ),
        (
            _on_archs(VADDPD_M256_ZEN4, SKL={"2": "3", "3": "11"}, ZEN1="11"),
            "vaddpd (%rax),%ymm1,%ymm0",
            "11.0c",
            None,
        ),
    ],
)
def test_the_average_row_keeps_one_set_of_archs(monkeypatch, record, line, text, register):
    monkeypatch.setattr(annotate_mod, "lookup", lambda *_, **__: [record])
    opts = AnnotateOptions(isa="x86", fmt="json", docs=False)
    rec = json.loads("".join(annotate_stream([f"\t{line}\n"], opts=opts, conn=_FakeConn())))[0]
    assert rec["annotation"].partition(" cpi=")[0] == f"lat={text}"
    assert rec.get("latency_register") == register
    assert "latency_operands" not in rec


def test_the_average_row_names_the_store_forward(monkeypatch):
    monkeypatch.setattr(annotate_mod, "lookup", lambda *_, **__: [VMOVUPD_M256_ZEN4])
    opts = AnnotateOptions(isa="x86", fmt="json", docs=False)
    lines = ["\tvmovupd %ymm0,(%rax)\n"]
    rec = json.loads("".join(annotate_stream(lines, opts=opts, conn=_FakeConn())))[0]
    assert rec["annotation"].startswith("lat=11.0c (store forward) ")
    assert rec["latency_store_forward"] is True
