"""Issue #76 part 2: an arch alias that borrows another core's data must say so.

The Sapphire Rapids aliases resolve to EMR (uops.info has no SPR row). When
the catalog holds EMR timings, the CLI prints one stderr note per run naming
both and the rows carry the EMR tags; with no EMR timings it must not claim
rows exist. The per-row tag format is untouched.
"""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from simdref import cli as cli_mod
from simdref.models import Catalog, InstructionRecord, SourceVersion
from simdref.perf_sources import cores
from simdref.storage import build_sqlite

NOTE = "note: sapphirerapids has no own data; rows use EMR timings where available (same Golden Cove core)"
INPUT = "addq %rax, %rbx\nmovq %rax, %rbx\n"
# reg->reg ADD/MOV on EMR: the source->destination pair stores 1 cycle.
_EMR_LATENCIES = [
    {"start_op": "1", "target_op": "1", "cycles": "1"},
    {"start_op": "1", "target_op": "3", "cycles": "1"},
    {"start_op": "2", "target_op": "1", "cycles": "1"},
]


def _record(mnemonic: str, details: dict | None) -> InstructionRecord:
    return InstructionRecord(
        mnemonic=mnemonic,
        form=f"{mnemonic.upper()} (R64, R64)",
        summary="s.",
        architecture="x86",
        isa=["BASE"],
        operand_details=[
            {"idx": "1", "type": "reg", "w": "1"},
            {"idx": "2", "type": "reg", "r": "1"},
            {"idx": "3", "type": "flags", "w": "1"},
        ],
        arch_details=details,
    )


def _db(tmp_path, with_emr: bool) -> Path:
    path = tmp_path / f"issue-76-{with_emr}.db"
    details = (
        {"EMR": {"measurement": {"TP_loop": "0.50"}, "latencies": _EMR_LATENCIES}}
        if with_emr
        else None
    )
    build_sqlite(
        Catalog(
            intrinsics=[],
            instructions=[_record("ADD", details), _record("MOV", details)],
            sources=[
                SourceVersion(source="t", version="t", fetched_at="2025-01-01", url="test://")
            ],
            generated_at="2025-01-01",
        ),
        path,
    )
    return path


def _annotate(tmp_path, monkeypatch, arch: str, with_emr: bool = True):
    # The note comes from the core table, not the catalog: hide the
    # identity tools so the matcher path is deterministic.
    monkeypatch.setattr("simdref.asm_identity._tool_path", lambda *args: None)
    monkeypatch.setattr(cli_mod, "ensure_runtime", lambda: None)
    monkeypatch.setattr(cli_mod, "SQLITE_PATH", _db(tmp_path, with_emr))
    result = CliRunner().invoke(
        cli_mod.app, ["annotate", "-", "--arch", arch, "--format", "json"], input=INPUT
    )
    assert result.exit_code == 0, result.stderr
    return result


def test_spr_alias_prints_one_fallback_note_and_uses_emr_rows(tmp_path, monkeypatch):
    result = _annotate(tmp_path, monkeypatch, "sapphirerapids")
    # One note per run, not one per annotated row.
    # rich wraps the note at the console width; count it on one line.
    assert " ".join(result.stderr.split()).count(NOTE) == 1
    records = json.loads(result.stdout)
    assert len(records) == 2
    for record in records:
        assert record["latency"] == 1.0
        assert "[EMR, measured]" in record["annotation"]


def test_no_emr_timings_makes_no_rows_claim(tmp_path, monkeypatch):
    result = _annotate(tmp_path, monkeypatch, "sapphirerapids", with_emr=False)
    assert "rows use EMR" not in result.stderr


def test_icelake_server_prints_no_note(tmp_path, monkeypatch):
    result = _annotate(tmp_path, monkeypatch, "icelake-server")
    assert "has no own data" not in result.stderr


def test_core_specs_stay_hashable():
    # A mutable field on the frozen CoreSpec breaks set(CANONICAL_CORES)
    # and would let a caller clear the note state mid-process.
    assert len(set(cores.CANONICAL_CORES)) == len(cores.CANONICAL_CORES)


def test_fallback_declaration_feeds_the_alias_index():
    # One declaration drives both: every declared alias resolves to the
    # declared core and carries the declared reason.
    for cid, (aliases, reason) in cores.FALLBACKS.items():
        for alias in aliases:
            assert cores.canonical_core_id(alias) == cid
            assert cores.fallback_reason(alias) == reason
