"""An x86 Jcc shows a range. Other branches and traps say what their cost depends on."""

from __future__ import annotations

import json

import pytest
from rich.console import Console

from simdref import annotate as annotate_mod
from simdref import cli
from simdref import ingest_catalog as ingest
from simdref.annotate import AnnotateOptions, _drop_rows, annotate_stream
from simdref.display import instruction_markdown, measurement_rows, perf_panel
from simdref.models import InstructionRecord, IntrinsicRecord, SourceVersion
from simdref.perf import branch_note


def _xml(iclass, category, form, cells):
    archs = "".join(
        f'<architecture name="{core}"><measurement TP_loop="{tp}" uops="1"/></architecture>'
        for core, tp in cells.items()
    )
    return (
        f'<instruction asm="{iclass}" string="{iclass} {form}" iclass="{iclass}" '
        f'category="{category}" extension="BASE" isa-set="I86">{archs}</instruction>'
    )


UOPS_XML = "<root>{}</root>".format(
    "".join(
        _xml(*row)
        for row in (
            ("JZ", "COND_BR", "(Rel8)", {"SKL": "0.50", "ZEN4": "0.50"}),
            ("JNZ", "COND_BR", "(Rel8)", {"SKL": "4.92", "ZEN4": "1.08"}),
            ("JP", "COND_BR", "(Rel8)", {"SKL": "2.75"}),
            ("JZ", "COND_BR", "(Rel32)", {"SKL": "0.50"}),
            ("JNZ", "COND_BR", "(Rel32)", {"SKL": "2.25"}),
            ("JRCXZ", "COND_BR", "(Rel8)", {"SKL": "1.00"}),
            ("LOOP", "COND_BR", "(Rel8)", {"SKL": "5.00"}),
            ("JMP", "UNCOND_BR", "(Rel8)", {"SKL": "4.90"}),
            ("CALL_NEAR", "CALL", "(Rel32)", {"SKL": "1.12"}),
            ("RET_NEAR", "RET", "", {"SKL": "9.73"}),
            ("INT3", "INTERRUPT", "", {}),
            ("XEND", "COND_BR", "", {}),
            ("VADDPS", "SSE", "(XMM, XMM, XMM)", {"SKL": "0.53"}),
        )
    )
)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """The x86 records of a catalog that ``build_catalog`` makes from ``UOPS_XML``."""
    path = tmp_path_factory.mktemp("uops") / "instructions.xml"
    path.write_text(UOPS_XML)
    version = SourceVersion(source="test", version="1", fetched_at="", url="")
    intrinsic = IntrinsicRecord(
        name="x", signature="x()", description="", header="", architecture="arm"
    )
    with pytest.MonkeyPatch.context() as patch:
        for name in dir(ingest):
            if name.startswith("fetch_"):
                patch.setattr(ingest, name, lambda *_: ("", version))
            elif name.startswith("parse_") and name.endswith(("_payload", "_calls", "_bundle")):
                patch.setattr(ingest, name, lambda *_: [])
        patch.setattr(ingest, "fetch_uops_xml", lambda: (path, version))
        patch.setattr(ingest, "parse_arm_intrinsics_payload", lambda _: [intrinsic])
        patch.setattr(ingest, "apply_cuda_docs", lambda *_: None)
        patch.setattr(ingest, "_ingest_perf_sources", lambda *_, **__: [])
        records = ingest.build_catalog().instructions
    return {record.form: record for record in records}


def _cell(built, form, core="SKL"):
    return built[form].arch_details[core]["measurement"]["TP_loop"]


def test_build_gives_each_jcc_the_range_of_its_form_and_core(built):
    for name in ("JZ", "JNZ", "JP"):
        assert _cell(built, f"{name} (Rel8)") == "0.50-4.92"
    assert _cell(built, "JZ (Rel8)", "ZEN4") == "0.50-1.08"
    assert _cell(built, "JZ (Rel32)") == _cell(built, "JNZ (Rel32)") == "0.50-2.25"


def test_build_keeps_each_other_row(built):
    kept = {"JRCXZ (Rel8)": "1.00", "LOOP (Rel8)": "5.00", "JMP (Rel8)": "4.90"}
    for form, value in (kept | {"VADDPS (XMM, XMM, XMM)": "0.53"}).items():
        assert _cell(built, form) == value


class _FakeConn:
    def close(self):
        pass


def _annotate(monkeypatch, record, line="x", **options):
    monkeypatch.setattr(annotate_mod, "lookup", lambda mnemonic, conn, isa=None: [record])
    monkeypatch.setattr(annotate_mod, "identity_keys", lambda texts, *_, **__: ["k"] * len(texts))
    monkeypatch.setattr(annotate_mod, "load_instruction_from_db", lambda *_: record)
    options = {"docs": False, "isa": "x86"} | options
    out = "".join(
        annotate_stream([f"\t{line}\n"], opts=AnnotateOptions(**options), conn=_FakeConn())
    )
    return json.loads(out)[0] if options.get("fmt") == "json" else out


def _record(architecture, mnemonic, cells, **metadata):
    """*cells* maps a core to ``(latency, cpi, source)``."""
    arch_details = {
        core: {
            "latencies": [{"cycles": lat}] if lat else [],
            "measurement": {"TP_loop": cpi} if cpi else {},
            "source": source,
            "source_kind": "modeled" if source == "llvm-mca" else "measured",
        }
        for core, (lat, cpi, source) in cells.items()
    }
    return InstructionRecord(
        mnemonic=mnemonic,
        form=mnemonic,
        summary="",
        architecture=architecture,
        metadata=metadata,
        arch_details=arch_details,
    )


def _jcc(cells):
    return _record(
        "x86",
        "JZ",
        {core: (None, cpi, "uops.info") for core, cpi in cells.items()},
        category="COND_BR",
        iclass="JZ",
    )


JE = _jcc({"SKL": "0.50-4.92", "ZEN4": "0.50-1.08", "ICL": "1.00-2.00"})


@pytest.mark.parametrize(
    ("agg", "low", "high", "text"),
    [
        ("avg", 2.0 / 3, 8.0 / 3, "0.67-2.67"),
        ("median", 0.5, 2.0, "0.50-2.0"),
        ("best", 0.5, 1.08, "0.50-1.08"),
        ("worst", 1.0, 4.92, "1.0-4.92"),
    ],
)
def test_the_aggregate_row_shows_a_range(monkeypatch, agg, low, high, text):
    record = _annotate(monkeypatch, JE, fmt="json", agg=agg)
    assert record["annotation"] == (
        f"lat=-c cpi={text} [{agg} of 3 archs, measured, not taken to taken]"
    )
    assert (record["cpi"], record["cpi_min"], record["cpi_max"]) == pytest.approx((high, low, high))
    assert record["branch_cost"] == "not taken to taken"


def test_a_latency_range_reaches_the_aggregate_row(monkeypatch):
    record = _record(
        "x86", "DIV", {"SKL": ("10-20", "6", "uops.info"), "ZEN4": ("12", "6", "uops.info")}
    )
    row = _annotate(monkeypatch, record, fmt="json")
    assert row["annotation"] == "lat=11.0-16.0c cpi=6.0 [avg of 2 archs, measured]"
    assert (row["latency"], row["latency_min"], row["latency_max"]) == (16.0, 11.0, 16.0)
    assert "cpi_min" not in row and "branch_cost" not in row


@pytest.mark.parametrize("form", ["JMP (Rel8)", "CALL_NEAR (Rel32)", "RET_NEAR"])
@pytest.mark.parametrize("arch", ["SKL", "ZEN4", None])
def test_a_branch_without_numbers_says_why(monkeypatch, built, form, arch):
    row = _annotate(monkeypatch, built[form], fmt="json", arch=arch)
    assert row["annotation"] == "lat=-c cpi=- [depends on the target]"
    assert row["branch_cost"] == "depends on the target"


@pytest.mark.parametrize("arch", ["SKL", None])
def test_a_trap_says_that_the_handler_sets_the_cost(monkeypatch, built, arch):
    row = _annotate(monkeypatch, built["INT3"], fmt="json", arch=arch)
    assert row["annotation"] == "lat=-c cpi=- [depends on the handler]"
    assert row["branch_cost"] == "depends on the handler"


@pytest.mark.parametrize(
    ("form", "arch", "tag"),
    [
        ("XEND", "SKL", "[missing:SKL]"),
        ("XEND", None, "[no data]"),
        ("JZ (Rel8)", "ICL", "[missing:ICL]"),
    ],
)
def test_a_row_that_lacks_a_measurement_keeps_its_tag(monkeypatch, built, form, arch, tag):
    row = _annotate(monkeypatch, built[form], fmt="json", arch=arch)
    assert row["annotation"] == f"lat=-c cpi=- {tag}"
    assert "branch_cost" not in row


@pytest.mark.parametrize("form", ["LOOP (Rel8)", "JRCXZ (Rel8)"])
def test_a_measured_branch_keeps_its_number_with_a_note(monkeypatch, built, form):
    row = _annotate(monkeypatch, built[form], fmt="json", arch="SKL")
    assert row["cpi"] is not None
    assert row["annotation"].endswith("[SKL, measured, depends on the target]")


def test_a_row_that_is_no_branch_gets_no_note(monkeypatch, built):
    row = _annotate(monkeypatch, built["VADDPS (XMM, XMM, XMM)"], fmt="json", arch="SKL")
    assert row["annotation"].endswith("[SKL, measured]")
    assert "branch_cost" not in row


def test_a_single_number_is_no_range(monkeypatch):
    """A catalog from before the ranges has one number for each Jcc."""
    row = _annotate(monkeypatch, _jcc({"SKL": "0.50"}), fmt="json", arch="SKL")
    assert row["annotation"] == "lat=-c cpi=0.50 [SKL, measured, depends on the target]"


def test_a_vendor_number_of_a_return_stays(monkeypatch):
    record = _record("x86", "RET", {"ZEN1": (None, "0.5", "amd-swopt")}, category="RET")
    record.metadata["iclass"] = "RET_NEAR"
    row = _annotate(monkeypatch, record, fmt="json", arch="ZEN1")
    assert row["cpi"] == 0.5
    assert row["annotation"].endswith(", if predicted]")


ARM_BRANCHES = [
    ("B", "branch_imm"),
    ("B.EQ", "condbranch"),
    ("CBZ", "compbranch"),
    ("CBEQ", "compbranch_imm"),
    ("CBGT", "compbranch_regs"),
    ("CBBEQ", "compbranch_regs2"),
    ("TBNZ", "testbranch"),
    ("BLRAA", "branch_reg"),
    ("RETAASPPC", "miscbranch"),
]
RISCV_BRANCHES = ["beq", "bgeu", "jal", "jalr", "c.j", "c.jr", "c.beqz", "cm.popret", "mret"]


@pytest.mark.parametrize(
    ("architecture", "mnemonic", "metadata"),
    [("arm", name, {"group": group}) for name, group in ARM_BRANCHES]
    + [("riscv", name, {"category": "Arithmetic"}) for name in RISCV_BRANCHES]
    + [("x86", "JMP", {"category": "UNCOND_BR"})],
)
def test_a_model_number_assumes_a_right_prediction(monkeypatch, architecture, mnemonic, metadata):
    record = _record(architecture, mnemonic, {"SKL": ("1", "0.5", "llvm-mca")}, **metadata)
    isa = {"arm": "arm", "riscv": "riscv", "x86": "x86"}[architecture]
    row = _annotate(monkeypatch, record, fmt="json", arch="SKL", isa=isa)
    assert row["annotation"].endswith("[SKL, modeled (llvm-mca), if predicted]")
    assert row["branch_cost"] == "if predicted"


@pytest.mark.parametrize(
    ("architecture", "mnemonic", "metadata"),
    [
        ("arm", "SVC", {"group": "exception"}),
        ("arm", "UDF", {"group": "perm_undef"}),
        ("riscv", "ecall", {}),
        ("riscv", "c.ebreak", {}),
        ("x86", "SYSCALL", {"category": "SYSCALL"}),
        ("x86", "UD2", {"category": "MISC", "iclass": "UD2"}),
    ],
)
def test_a_model_number_of_a_trap_has_the_handler_note(architecture, mnemonic, metadata):
    record = _record(architecture, mnemonic, {"SKL": ("1", "0.5", "llvm-mca")}, **metadata)
    assert branch_note(record, ["SKL"]) == "depends on the handler"


def test_other_records_have_no_note():
    for record in (
        _record("arm", "BIC", {}, group="log_shift"),
        _record("riscv", "bclr", {}),
        _record("ptx", "bra", {}),
    ):
        assert branch_note(record, list(record.arch_details)) == ""


@pytest.mark.parametrize("arch", ["SKL", None])
def test_a_second_run_gives_the_same_bytes(monkeypatch, built, arch):
    for record in (
        JE,
        built["JMP (Rel8)"],
        built["LOOP (Rel8)"],
        built["INT3"],
        _record("x86", "RET", {"SKL": ("1", None, "amd-swopt")}, category="RET"),
    ):
        for block in (False, True):
            first = _annotate(monkeypatch, record, arch=arch, block=block)
            lines = first.rstrip("\n").split("\n")
            again = "".join(
                annotate_stream(
                    [line + "\n" for line in lines],
                    opts=AnnotateOptions(arch=arch, docs=False, isa="x86", block=block),
                    conn=_FakeConn(),
                )
            )
            assert again == first
        row = _annotate(monkeypatch, record, arch=arch).split("# ")[1].strip()
        assert _drop_rows(f"\tinsn   # {row}") == "\tinsn"


@pytest.mark.parametrize(
    ("form", "arch", "expected"),
    [
        ("JZ (Rel8)", "SKL", "[SKL, measured, not taken to taken]: lat=-c cpi=0.50-4.92"),
        ("JMP (Rel8)", "SKL", "[depends on the target]: lat=-c cpi=-"),
        ("JZ (Rel8)", None, "[measured, not taken to taken]: lat=-c cpi=0.50-3.0"),
        ("JMP (Rel8)", None, "performance: depends on the target"),
    ],
)
def test_the_plain_query_says_the_same(monkeypatch, capsys, built, form, arch, expected):
    monkeypatch.setattr(cli, "ensure_runtime", lambda: None)
    cli._print_non_interactive_summary("q", records=[built[form]], arch=arch)
    assert expected in capsys.readouterr().out


@pytest.mark.parametrize(
    ("form", "line"),
    [
        ("JZ (Rel8)", "branch: not taken to taken"),
        ("JMP (Rel8)", "branch: depends on the target"),
        ("LOOP (Rel8)", "branch: depends on the target"),
        ("VADDPS (XMM, XMM, XMM)", None),
    ],
)
def test_the_panel_and_the_hover_have_one_line_for_a_branch(built, form, line):
    console = Console(width=100, color_system=None)
    with console.capture() as capture:
        console.print(perf_panel(measurement_rows(built[form]), "measured"))
    found = [text.strip("│ ") for text in capture.get().splitlines() if "branch:" in text]
    assert found == ([line] if line else [])
    hover = instruction_markdown(built[form]).splitlines()
    assert [text for text in hover if text.startswith("branch:")] == found


def test_the_llm_payload_has_the_low_end_and_the_label(built):
    payload = cli._llm_instruction_payload(built["JZ (Rel8)"])
    assert payload["branch_cost"] == "not taken to taken"
    timing = payload["timing"]["SKL"]
    assert (timing["cpi_min"], timing["cpi"]) == (0.5, 4.92)
    (pinned,) = cli._pin_arch([payload], "SKL")
    assert pinned["cpi"] == "0.50-4.92"
    assert cli._llm_instruction_payload(built["INT3"])["branch_cost"] == "depends on the handler"
    plain = cli._llm_instruction_payload(built["VADDPS (XMM, XMM, XMM)"])
    assert "branch_cost" not in plain and "cpi_min" not in plain["timing"]["SKL"]


def test_a_pinned_core_without_a_number_has_the_label(built):
    for form in ("JMP (Rel8)", "RET_NEAR"):
        (pinned,) = cli._pin_arch([cli._llm_instruction_payload(built[form])], "SKL")
        assert (pinned["lat"], pinned["cpi"]) == ("-", "-")
        assert pinned["branch_cost"] == "depends on the target"


def test_a_trap_keeps_its_label_on_a_core_without_a_time_for_it():
    record = _record("x86", "INT3", {"ZEN4": (None, "100", "uops.info")}, category="INTERRUPT")
    record.isa = ["I86"]
    (pinned,) = cli._pin_arch([cli._llm_instruction_payload(record)], "SKL")
    assert (pinned["cpi"], pinned["timing"]) == ("-", {})
    assert pinned["branch_cost"] == "depends on the handler"


def test_a_pinned_core_has_its_own_label():
    cells = {"SKL": (None, None, "uops.info"), "ZEN5": (None, "0.5", "amd-swopt")}
    payload = cli._llm_instruction_payload(_record("x86", "JMP", cells, category="UNCOND_BR"))
    labels = {core: cli._pin_arch([payload], core)[0]["branch_cost"] for core in cells}
    assert labels == {"SKL": "depends on the target", "ZEN5": "if predicted"}


def test_a_merged_timing_keeps_the_low_end_of_the_value_it_shows():
    wide, narrow, single = ({"SKL": {"lat": None, "cpi": high}} for high in (4.0, 2.0, 1.0))
    wide["SKL"]["cpi_min"] = narrow["SKL"]["cpi_min"] = 0.5
    assert cli._merge_timing([wide, narrow])["SKL"] == narrow["SKL"]
    assert cli._merge_timing([narrow, single])["SKL"] == single["SKL"]


def test_the_json_summary_has_the_low_end_and_the_label(monkeypatch, capsys, built):
    monkeypatch.setattr(cli, "ensure_runtime", lambda: None)
    records = [built["JZ (Rel8)"], built["VADDPS (XMM, XMM, XMM)"]]
    cli._print_non_interactive_summary("q", records=records, arch="SKL", as_json=True)
    jcc, plain = json.loads(capsys.readouterr().out)["variants"]
    assert jcc["branch_cost"] == "not taken to taken"
    (cell,) = jcc["per_arch"]
    assert (cell["tput_cpi_min"], cell["tput_cpi"]) == (0.5, 4.92)
    assert jcc["aggregate"]["tput_cpi_min"] == 0.5
    assert "branch_cost" not in plain and "tput_cpi_min" not in plain["per_arch"][0]
