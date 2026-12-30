"""The tables at the widths of a real terminal: 80 columns, and the TUI pane inside them.

Nothing but the ports is cut. What does not fit is left out, and a note names it.
"""

from __future__ import annotations

import io
import re

import pytest
import typer
from rich.console import Console

from simdref import display
from simdref.models import Catalog, InstructionRecord
from simdref.search import SearchResult

LONG_NAME = "svwrite_lane_za8_za32_fpm_s8_x4_single_longer_than_any_column"


def _core(source: str, ports: str, latency: str = "8-11", **extra) -> dict:
    return {
        "source": source,
        "source_kind": "measured" if source == "uops.info" else "modeled",
        "measurement": {"TP_loop": "0.333", "uops": "1", "ports": ports, **extra},
        "latencies": [{"cycles": latency}],
    }


ARM = InstructionRecord(
    mnemonic="LD1",
    form="LD1 (V0.4S, [X0])",
    summary="Load.",
    architecture="arm",
    isa=["NEON"],
    arch_details={
        "neoverse-v3ae": _core("arm-swopt", "0.33*L120 0.33*L121 0.33*LS0", kind="load")
        | {"uops_source": "llvm-mca", "ports_source": "llvm-mca"},
        "thunderx2t99": _core("llvm-mca", "0.50*THX2T99P4 0.50*THX2T99P5", kind="load"),
    },
)
X86 = InstructionRecord(
    mnemonic="ADDPS",
    form="ADDPS (XMM, M128)",
    summary="Add.",
    architecture="x86",
    isa=["SSE"],
    arch_details={"EMR": _core("uops.info", "1*p01+1*p23A", TP_ports="0.50")},
)


def _render(monkeypatch, width: int, draw) -> str:
    console = Console(width=width, file=io.StringIO(), color_system=None)
    monkeypatch.setattr(display, "console", console)
    draw()
    return console.file.getvalue()


def _cells(text: str) -> set[str]:
    return {cell.strip() for line in text.splitlines() for cell in re.split("[│┃]", line)}


def _timings(monkeypatch, record: InstructionRecord, width: int) -> str:
    rows = display.measurement_rows(record)
    return _render(monkeypatch, width, lambda: display.print_perf_tables(rows))


def test_a_narrow_table_leaves_out_the_ports_and_says_so(monkeypatch):
    text = _timings(monkeypatch, ARM, 80)
    whole = {"neoverse-v3ae", "thunderx2t99", "arm-swopt", "llvm-mca", "8-11", "0.333", "load"}
    assert whole <= _cells(text)
    assert "…" not in text
    assert "THX2T99P4" not in text
    assert "hidden, the terminal is too narrow: ports, ports src" in text


def test_the_source_of_the_uops_goes_after_the_ports(monkeypatch):
    # The pane of the TUI on an 80-column terminal gives a panel 70 columns.
    text = _timings(monkeypatch, ARM, 70)
    assert {"neoverse-v3ae", "arm-swopt", "8-11", "0.333", "load"} <= _cells(text)
    assert "too narrow: uops src, ports, ports src" in " ".join(text.replace("│", " ").split())


def test_a_wide_table_shows_each_column(monkeypatch):
    text = _timings(monkeypatch, ARM, 130)
    assert {"uops src", "ports src", "0.50*THX2T99P4 0.50*THX2T99P5"} <= _cells(text)
    assert "hidden" not in text


def test_the_headers_wrap_before_the_ports_go(monkeypatch):
    text = _timings(monkeypatch, X86, 74)
    assert {"EMR", "uops.info", "8-11", "0.333", "1*p01+1*p23A"} <= _cells(text)
    assert "CPI ports" not in text and "hidden" not in text


def test_the_tui_uses_the_same_table():
    tui = pytest.importorskip("simdref.tui")
    payload = tui.SimdrefApp(initial_view="annotate")._build_instruction_payload(ARM)
    [panel] = [entry[1] for entry in payload if entry[0] == "collapsible"]
    # One panel serves each width: the pane keeps it through a resize.
    for width, hidden in ((70, True), (130, False)):
        console = Console(width=width, file=io.StringIO(), color_system=None)
        console.print(panel)
        text = console.file.getvalue()
        assert {"neoverse-v3ae", "8-11", "0.333", "load"} <= _cells(text)
        assert ("hidden" in text) == hidden


@pytest.mark.parametrize("width, summary", ((80, False), (100, True)))
def test_the_result_list_never_cuts_a_name(monkeypatch, width, summary):
    result = SearchResult("intrinsic", LONG_NAME, LONG_NAME, "Write the lanes", 1.0)
    text = _render(
        monkeypatch,
        width,
        lambda: display.render_search_results([(result, "Arm", "SME2", "-", "-")]),
    )
    assert "…" not in text
    assert ("Write" in text) == summary
    # The name is the one column with an underscore, a piece of it stands on each line.
    column = next(
        i for i, cell in enumerate(re.split("[│┃]", text.splitlines()[1])) if "query" in cell
    )
    lines = [re.split("[│┃]", line) for line in text.splitlines()[3:-1]]
    assert "".join(line[column].strip() for line in lines) == LONG_NAME


def test_names_and_links_wrap_in_the_panels(monkeypatch):
    link = "https://example.org/" + "x" * 90
    table = display.field_table()
    display.add_literal_row(table, "url", link)
    text = _render(monkeypatch, 80, lambda: display.console.print(table))
    assert link in "".join(text.split())

    record = InstructionRecord(mnemonic="X", form="X", summary="", linked_intrinsics=[LONG_NAME])
    catalog = Catalog(intrinsics=[], instructions=[record], sources=[], generated_at="")
    text = _render(monkeypatch, 60, lambda: display.print_mapping("intrinsic", catalog, record))
    assert LONG_NAME in "".join(re.split(r"[│\s-]+", text))


def test_operand_flags_wrap(monkeypatch):
    operand = {"idx": "1", "type": "flags", "flag_CF": "r/w", "suppressed": "1"}
    record = InstructionRecord(mnemonic="ADC", form="ADC", summary="", operand_details=[operand])
    text = _render(monkeypatch, 74, lambda: display.console.print(display.operand_panel(record)))
    assert "…" not in text


def test_doctor_shows_whole_paths(monkeypatch, tmp_path):
    from simdref import cli

    missing = tmp_path / ("folder_" + "x" * 80) / "catalog.db"
    monkeypatch.setattr(cli, "SQLITE_PATH", missing)
    console = Console(width=80, file=io.StringIO(), color_system=None)
    monkeypatch.setattr(cli, "console", console)
    with pytest.raises(typer.Exit):
        cli.doctor()
    assert str(missing) in "".join(console.file.getvalue().split())
