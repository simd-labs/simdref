"""Tests for the `simdref llm` subcommand and its helpers.

Uses the shared dev-install catalog at ``data/derived/``; tests that only
exercise pure helpers (formatters, filter, schema) construct fixtures inline.
"""

import contextlib
import io
import json
import tempfile
import unittest
import unittest.mock
from pathlib import Path

from typer.testing import CliRunner

from simdref import cli
from simdref.cli import (
    LLM_EXIT_AMBIGUOUS,
    LLM_EXIT_MATCH,
    LLM_EXIT_NO_MATCH,
    LLM_EXIT_USAGE,
    _llm_exit_code,
    _llm_format_markdown,
    _llm_schema_payload,
    _record_has_source_kind,
    app,
)
from simdref.models import Catalog, InstructionRecord, IntrinsicRecord
from simdref.storage import CATALOG_PATH, SQLITE_PATH, build_sqlite, open_db


runner = CliRunner()


class LlmPureHelperTests(unittest.TestCase):
    def test_exit_code_exact_match_returns_zero(self):
        payload = {"query": "_mm_add_epi32", "mode": "exact", "result": {"intrinsic": "x"}}
        self.assertEqual(_llm_exit_code(payload), LLM_EXIT_MATCH)

    def test_exit_code_search_without_results_is_no_match(self):
        self.assertEqual(_llm_exit_code({"mode": "search", "results": []}), LLM_EXIT_NO_MATCH)

    def test_exit_code_multiple_exact_instructions_is_ambiguous(self):
        payload = {
            "query": "add",
            "mode": "exact",
            "match_kind": "instruction",
            "results": [{"query": "add"}, {"query": "add"}],
        }
        self.assertEqual(_llm_exit_code(payload), LLM_EXIT_AMBIGUOUS)

    def test_format_markdown_includes_intrinsic_fields(self):
        payload = {
            "query": "_mm_add_epi32",
            "mode": "exact",
            "match_kind": "intrinsic",
            "result": {
                "intrinsic": "_mm_add_epi32",
                "signature": "__m128i _mm_add_epi32(__m128i, __m128i)",
                "isa": ["SSE2"],
                "instructions": ["paddd"],
                "lat": "1",
                "cpi": "0.5",
                "summary": "Add packed 32-bit integers.",
            },
        }
        md = _llm_format_markdown(payload)
        self.assertIn("_mm_add_epi32", md)
        self.assertIn("SSE2", md)
        self.assertIn("Add packed 32-bit integers.", md)

    def test_schema_payload_declares_expected_top_level_fields(self):
        schema = _llm_schema_payload()
        self.assertIn("query", schema["properties"])
        self.assertIn("mode", schema["properties"])
        self.assertIn("results", schema["properties"])


class LlmCliIntegrationTests(unittest.TestCase):
    """End-to-end tests against the dev-install catalog."""

    @classmethod
    def setUpClass(cls):
        if not CATALOG_PATH.exists() or not SQLITE_PATH.exists():
            raise unittest.SkipTest(
                f"on-disk catalog missing (expected {CATALOG_PATH} and {SQLITE_PATH}); "
                "run `simdref build` or `simdref update --from-release` "
                "to provision it before running integration tests"
            )

    def test_llm_schema_emits_json_schema(self):
        result = runner.invoke(app, ["llm", "schema"])
        self.assertEqual(result.exit_code, 0, result.output)
        payload = json.loads(result.output)
        self.assertEqual(payload["title"], "simdref.llm")

    def test_llm_list_emits_filter_spec(self):
        result = runner.invoke(app, ["llm", "list"])
        self.assertEqual(result.exit_code, 0, result.output)
        payload = json.loads(result.output)
        self.assertIn("family_order", payload)
        self.assertIn("default_enabled", payload)

    def test_llm_list_markdown_format(self):
        result = runner.invoke(app, ["llm", "list", "--format", "markdown"])
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn("ISA families", result.output)

    def test_llm_usage_error_on_unknown_format(self):
        result = runner.invoke(app, ["llm", "query", "_mm_add_epi32", "--format", "xml"])
        self.assertEqual(result.exit_code, LLM_EXIT_USAGE)

    def test_llm_exact_intrinsic_match_returns_zero(self):
        result = runner.invoke(app, ["llm", "query", "_mm_add_epi32"])
        # Exit code 0 on match, 2 if the dev catalog doesn't carry this intrinsic.
        self.assertIn(result.exit_code, (LLM_EXIT_MATCH, LLM_EXIT_NO_MATCH), result.output)
        if result.exit_code == LLM_EXIT_MATCH:
            payload = json.loads(result.output)
            self.assertEqual(payload["mode"], "exact")

    def test_llm_no_match_returns_two(self):
        result = runner.invoke(app, ["llm", "query", "nonsense_query_xyz_definitely_missing"])
        self.assertEqual(result.exit_code, LLM_EXIT_NO_MATCH, result.output)

    def test_llm_ndjson_emits_one_object_per_line(self):
        result = runner.invoke(app, ["llm", "query", "_mm_add_epi32", "--format", "ndjson"])
        if result.exit_code != LLM_EXIT_MATCH:
            self.skipTest("catalog does not carry _mm_add_epi32 in this environment")
        # Exact-match intrinsic: a single JSON line.
        lines = [l for l in result.output.strip().splitlines() if l.strip()]
        self.assertGreaterEqual(len(lines), 1)
        # Every line must be parseable JSON on its own.
        for line in lines:
            json.loads(line)

    def test_llm_invalid_preset_exits_usage(self):
        result = runner.invoke(
            app, ["llm", "query", "_mm_add_epi32", "--preset", "not_a_real_preset"]
        )
        self.assertEqual(result.exit_code, LLM_EXIT_USAGE, result.output)
        # CliRunner defaults to mix_stderr=True in click<8.2, so stderr is
        # already folded into result.output. Accessing result.stderr in that
        # mode raises ValueError, so don't — result.output is sufficient.
        self.assertIn("unknown --preset", result.output)

    def test_llm_list_pattern_emits_ndjson(self):
        result = runner.invoke(app, ["llm", "list", "--pattern", "_mm_add_epi32"])
        if result.exit_code == LLM_EXIT_NO_MATCH:
            self.skipTest("catalog does not carry _mm_add_epi32 in this environment")
        self.assertEqual(result.exit_code, LLM_EXIT_MATCH, result.output)
        lines = [l for l in result.output.strip().splitlines() if l.strip()]
        self.assertGreaterEqual(len(lines), 1)
        for line in lines:
            rec = json.loads(line)
            self.assertIn(rec["kind"], ("intrinsic", "instruction"))
            self.assertIn("isa", rec)
            self.assertIn("category", rec)

    def test_llm_list_pattern_no_match_returns_two(self):
        result = runner.invoke(
            app, ["llm", "list", "--pattern", "__definitely_nothing_matches_this__"]
        )
        self.assertEqual(result.exit_code, LLM_EXIT_NO_MATCH, result.output)

    def test_llm_list_pattern_with_isa_filters(self):
        result = runner.invoke(app, ["llm", "list", "--pattern", "*", "--isa", "Arm"])
        if result.exit_code == LLM_EXIT_NO_MATCH:
            self.skipTest("catalog has no Arm entries in this environment")
        self.assertEqual(result.exit_code, LLM_EXIT_MATCH, result.output)
        lines = [l for l in result.output.strip().splitlines() if l.strip()]
        self.assertGreater(len(lines), 0)

    def test_llm_batch_mixed_match_no_match(self):
        stdin = "_mm_add_epi32\n__definitely_missing__\n"
        result = runner.invoke(app, ["llm", "batch"], input=stdin)
        self.assertEqual(result.exit_code, 0, result.output)
        lines = [l for l in result.output.strip().splitlines() if l.strip()]
        self.assertEqual(len(lines), 2)
        records = [json.loads(l) for l in lines]
        self.assertEqual({r["query"] for r in records}, {"_mm_add_epi32", "__definitely_missing__"})
        missing_rec = next(r for r in records if r["query"] == "__definitely_missing__")
        self.assertEqual(missing_rec["status"], "no_match")

    def test_llm_batch_skips_blank_and_comment_lines(self):
        stdin = "\n# a comment\n_mm_add_epi32\n\n"
        result = runner.invoke(app, ["llm", "batch"], input=stdin)
        self.assertEqual(result.exit_code, 0, result.output)
        lines = [l for l in result.output.strip().splitlines() if l.strip()]
        self.assertEqual(len(lines), 1)
        rec = json.loads(lines[0])
        self.assertEqual(rec["query"], "_mm_add_epi32")


class LlmSchemaCompletenessTests(unittest.TestCase):
    def test_schema_declares_catalog_meta(self):
        schema = _llm_schema_payload()
        self.assertIn("generated_at", schema["properties"])
        self.assertIn("source_versions", schema["properties"])

    def test_schema_declares_instruction_refs(self):
        schema = _llm_schema_payload()
        result = schema["properties"]["result"]
        self.assertIn("instruction_refs", result["properties"])
        refs = result["properties"]["instruction_refs"]
        ref_props = refs["items"]["properties"]
        for field in ("key", "name", "form", "architecture", "xed", "resolution", "match_count"):
            self.assertIn(field, ref_props)


class LlmSourceKindFilterTests(unittest.TestCase):
    def test_record_has_measured_source(self):
        rec = {
            "arch_details": {
                "SKL": {"latency": "4", "source_kind": "measured"},
            },
        }
        self.assertTrue(_record_has_source_kind(rec, "measured"))
        self.assertFalse(_record_has_source_kind(rec, "modeled"))

    def test_record_default_source_is_measured(self):
        rec = {"arch_details": {"SKL": {"latency": "4"}}}
        self.assertTrue(_record_has_source_kind(rec, "measured"))

    def test_record_has_source_kind_via_slim_field(self):
        # Bug C regression: instruction payloads from `_llm_instruction_payload`
        # don't carry `arch_details` — they expose a slim `source_kinds` list.
        rec = {"query": "xor", "source_kinds": ["measured"]}
        self.assertTrue(_record_has_source_kind(rec, "measured"))
        self.assertFalse(_record_has_source_kind(rec, "modeled"))

    def test_a_mixed_payload_holds_both_kinds(self):
        rec = {"query": "xor", "source_kinds": ["mixed"]}
        self.assertTrue(_record_has_source_kind(rec, "measured"))
        self.assertTrue(_record_has_source_kind(rec, "modeled"))

    def test_llm_batch_measured_filter_keeps_bare_mnemonic_matches(self):
        # End-to-end: a bare mnemonic dispatched through `_find_instructions_fast`
        # must survive `--source-kind measured` filtering — previously every
        # variant was dropped because the slim payload had no arch_details.
        stdin = "xor\n"
        result = runner.invoke(app, ["llm", "batch", "--source-kind", "measured"], input=stdin)
        self.assertEqual(result.exit_code, 0, result.output)
        lines = [l for l in result.output.strip().splitlines() if l.strip()]
        self.assertEqual(len(lines), 1)
        rec = json.loads(lines[0])
        self.assertEqual(rec["status"], "match", rec)

    def test_an_att_name_finds_the_intel_row(self):
        # An exact name wins, so addw stays the RISC-V instruction.
        for query, mnemonic in {
            "movzbl": "MOVZX",
            "movslq": "MOVSXD",
            "addq": "ADD",
            "cltq": "CDQE",
            "addw": "addw",
        }.items():
            found = {item.mnemonic for item in cli._find_instructions_fast(query)}
            self.assertEqual(found, {mnemonic}, query)
        self.assertEqual(cli._find_instructions_fast("fooq"), [])


def _slot(kind: str, latency: str) -> dict:
    return {"source_kind": kind, "latencies": [{"cycles": latency}], "measurement": {"TP": "1"}}


class LlmFilterTests(unittest.TestCase):
    """The filters on a catalog with 80 rows that rank above the wanted ones."""

    @classmethod
    def setUpClass(cls):
        def intrinsic(name, isa, supported="", instructions=()):
            return IntrinsicRecord(
                name=name,
                signature=f"void {name}(void)",
                description="add",
                header="x.h",
                architecture="arm" if supported else "x86",
                isa=[isa],
                metadata={"supported_architectures": supported} if supported else {},
                instructions=list(instructions),
            )

        def instruction(form, details, mnemonic="ADDX", architecture="x86", isa="AVX2"):
            return InstructionRecord(
                mnemonic=mnemonic,
                form=f"{mnemonic} ({form})",
                summary="add",
                architecture=architecture,
                isa=[isa],
                arch_details=details,
            )

        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.path = path = Path(cls.tmp.name) / "catalog.db"
        catalog = Catalog(
            intrinsics=[intrinsic(f"add_sse_{i}", "SSE2") for i in range(80)]
            + [intrinsic(f"add_avx_{i}", "AVX2") for i in range(3)]
            + [
                intrinsic("add_a64", "NEON", "A64"),
                intrinsic("add_a32", "NEON", "v7/A32"),
                intrinsic("add_timed", "AVX2", instructions=["ADDX (XMM)"]),
                intrinsic("maxx", "CUDA"),
            ],
            instructions=[
                instruction("XMM", {"SKL": _slot("measured", "3"), "ZEN4": _slot("modeled", "4")}),
                instruction("YMM", {}),
                instruction("D0", {"SKL": _slot("modeled", "2")}, "MAXX", "arm", "NEON"),
                instruction("Rel8", {"SKL": _slot("measured", "1")}, "JZ", isa="I86"),
                instruction("M8", {}, "SETZ", isa="I386"),
                instruction("W0", {}, "SETE", "arm", "A64"),
                instruction("X1", {}, "SETZ", "riscv", "I"),
                instruction("I8", {"ZEN4": _slot("measured", "1")}, "INT", isa="I86"),
                instruction("K1", {}, "FBLD", isa="AVX512F"),
                instruction("M80", {}, "FBLD", isa="X87"),
            ],
            sources=[],
            generated_at="2026-01-01T00:00:00+00:00",
        )
        build_sqlite(catalog, path)
        cls.conn = open_db(path)
        cls.addClassCleanup(cls.conn.close)

    def names(self, query="add", limit=8, preset=None, isa=None, source_kind="any", arch=None):
        state, kind = cli._filters_or_exit(preset, isa, source_kind)
        with unittest.mock.patch.object(cli, "_find_instructions_fast", lambda query: []):
            payload = cli._build_llm_payload(self.conn, query, limit, state, kind, arch)
        return [r["query"] for r in payload.get("results", [payload.get("result")])]

    def test_filters_act_before_the_limit(self):
        self.assertEqual(len(self.names(isa=["AVX"], limit=2)), 2)
        timed = {"ADDX (XMM)", "add_timed"}
        self.assertEqual(set(self.names(arch="SKL", limit=2)), timed)
        self.assertEqual(set(self.names(source_kind="measured", limit=2)), timed)

    def test_no_payload_is_built_for_a_row_without_the_wanted_timing(self):
        with unittest.mock.patch.object(cli, "_llm_payload", wraps=cli._llm_payload) as payload:
            self.names(arch="SKL", limit=2)
        built = {
            call.args[1].name for call in payload.call_args_list if hasattr(call.args[1], "name")
        }
        self.assertEqual(built, {"add_timed"})

    def test_arm_presets_keep_their_instruction_set(self):
        self.assertEqual(self.names(preset="arm32"), ["add_a32"])
        self.assertEqual(self.names(preset="arm64"), ["add_a64"])

    def test_source_kind_judges_the_pinned_core(self):
        self.assertEqual(self.names("add_timed", arch="ZEN4", source_kind="modeled"), ["add_timed"])
        self.assertEqual(self.names("add_timed", arch="ZEN4", source_kind="measured"), [])

    def test_a_catalog_key_wins_over_the_bytes_of_the_same_text(self):
        other = lambda lines, isa, conn: ["x86:ADDX (XMM)"]  # noqa: E731
        with unittest.mock.patch("simdref.lsp.identity_keys", other):
            self.assertEqual(self.names("ADDX (YMM)"), ["ADDX (YMM)"])

    def test_a_name_wins_over_the_bytes_of_the_same_word(self):
        """fadd alone assembles to the x87 FADDP; the query asks for each fadd."""
        other = lambda lines, isa, conn: ["x86:ADDX (XMM)"]  # noqa: E731
        with unittest.mock.patch("simdref.lsp.identity_keys", other):
            self.assertEqual(self.names("addx"), ["ADDX (XMM)", "ADDX (YMM)"])

    def test_each_name_of_an_x86_condition_finds_the_instruction(self):
        self.assertEqual(self.names("je"), ["JZ (Rel8)"])
        self.assertEqual(self.names("JE"), ["JZ (Rel8)"])
        self.assertEqual(self.names("jz"), ["JZ (Rel8)"])
        self.assertEqual(self.names("jne"), [])

    def test_a_condition_name_keeps_the_arm_instruction_and_adds_x86_only(self):
        self.assertEqual(self.names("sete"), ["SETE (W0)", "SETZ (M8)"])

    def test_a_base_form_stays_on_a_core_without_a_time_for_it(self):
        self.assertEqual(self.names("int", arch="SKL"), ["INT (I8)"])
        self.assertEqual(self.names("int", arch="SKL", source_kind="measured"), [])
        self.assertEqual(self.names("ADDX (YMM)", arch="SKL"), [])

    def test_a_search_gives_untimed_rows_only_when_no_row_has_a_time(self):
        self.assertEqual(self.names("add fbld", arch="SKL", limit=1), ["FBLD (M80)"])
        self.assertEqual(self.names("add fbld", arch="SKL", source_kind="measured"), [])
        self.assertEqual(self.names("add fbld", arch="SKL", isa=["AVX"]), [])
        self.assertEqual(self.names("add fbld", arch="neoverse-v2"), [])

    def test_an_intrinsic_does_not_hide_the_instruction_of_the_same_name(self):
        self.assertEqual(self.names("maxx"), ["maxx"])
        self.assertEqual(self.names("maxx", isa=["Arm"]), ["MAXX (D0)"])
        self.assertEqual(self.names("maxx", arch="SKL"), ["MAXX (D0)"])
        self.assertEqual(self.names("maxx", isa=["SSE"]), [])
        detail = cli._build_llm_payload(self.conn, "maxx", 8)["detail"]
        self.assertEqual(detail, "also an instruction, select it with --isa: Arm")
        self.assertNotIn("detail", cli._build_llm_payload(self.conn, "add_avx_1", 8))
        self.assertIn("MAXX (D0)", cli._render_manpage(self.conn, "MAXX"))
        self.assertNotIn("MAXX (D0)", cli._render_manpage(self.conn, "maxx"))
        for arch in (None, "SKL"):
            out = io.StringIO()
            with (
                self.subTest(arch=arch),
                unittest.mock.patch.object(cli, "ensure_runtime", lambda: None),
                unittest.mock.patch.object(cli, "open_db", lambda: open_db(self.path)),
                contextlib.redirect_stdout(out),
            ):
                self.assertEqual(cli._smart_lookup("maxx", arch=arch), 0)
                self.assertIn("[MAXX (D0)]", out.getvalue())
                self.assertEqual("CUDA" in out.getvalue(), arch is None)

    def test_outer_spaces_and_bad_bytes_do_not_stop_a_query(self):
        self.assertEqual(self.names(" add_avx_1\n"), ["add_avx_1"])
        self.assertEqual(self.names("add_avx_1 \udcff"), ["add_avx_1"])

    def test_an_unknown_filter_value_is_a_usage_error(self):
        for args in (
            ["query", "add", "--isa", "sse"],
            ["query", "add", "--source-kind", "best"],
            ["query", " "],
            ["batch", "--isa", "sse"],
            ["batch", "--source-kind", "best"],
            ["list", "--pattern", "add*", "--isa", "sse"],
        ):
            with self.subTest(args=args):
                result = runner.invoke(app, ["llm", *args], input="add\n")
                self.assertEqual(result.exit_code, LLM_EXIT_USAGE, result.output)

    def test_schema_allows_the_values_of_the_catalog(self):
        result = _llm_schema_payload()["properties"]["result"]["properties"]
        kinds = result["timing"]["additionalProperties"]["properties"]["source_kind"]["enum"]
        self.assertIn("mixed", kinds)
        refs = result["instruction_refs"]["items"]["properties"]
        self.assertEqual(refs["match_count"]["type"], ["integer", "string"])


if __name__ == "__main__":
    unittest.main()


def test_op_gives_each_operation_and_an_error_for_a_name_without_one(tmp_path, monkeypatch):
    def instruction(mnemonic, form, architecture="x86", operation="", linked=()):
        return InstructionRecord(
            mnemonic=mnemonic,
            form=f"{mnemonic} ({form})",
            summary="add",
            architecture=architecture,
            description={"Operation": operation} if operation else {},
            linked_intrinsics=list(linked),
        )

    intrinsics = [
        IntrinsicRecord(
            name=f"vmla_{i}",
            signature=f"void vmla_{i}(void)",
            description="add",
            header="x.h",
            architecture="arm",
            doc_sections={"ACLE Operation": f"V[d] = {i};"},
        )
        for i in range(7)
    ]
    instructions = [
        instruction("PADDX", "XMM", operation="DEST := SRC;"),
        instruction("PADDX", "YMM", operation="DEST := SRC;"),
        instruction("MLAX", "D0", "arm", linked=[record.name for record in intrinsics]),
        instruction("VNEWX", "ZMM"),
    ]
    path = tmp_path / "catalog.db"
    build_sqlite(Catalog(intrinsics, instructions, [], "2026-01-01T00:00:00+00:00"), path)
    monkeypatch.setattr(cli, "open_db", lambda: open_db(path))
    monkeypatch.setattr(cli, "ensure_runtime", lambda: None)

    arm = runner.invoke(app, ["llm", "op", "mlax"])
    assert arm.exit_code == LLM_EXIT_MATCH, arm.output
    assert [f"V[d] = {i};" in arm.stdout for i in range(7)] == [True] * 5 + [False] * 2
    assert "2 more operations of mlax: vmla_5 vmla_6" in arm.stdout
    assert "V[d] = 6;" in runner.invoke(app, ["llm", "op", "vmla_6"]).stdout

    mixed = runner.invoke(app, ["llm", "op", "vnewx", "paddx", "nothing"])
    assert mixed.exit_code == LLM_EXIT_NO_MATCH
    assert mixed.stdout == "PADDX (x86): add\nDEST := SRC;\n\n"
    assert "no operation for VNEWX (x86): add" in mixed.stderr
    assert "no operation for nothing, which is not in the catalog" in mixed.stderr


def test_op_of_an_rvv_intrinsic_is_the_operation_of_its_instruction(tmp_path, monkeypatch):
    instruction = InstructionRecord(
        mnemonic="vadd.vv",
        form="vadd.vv",
        summary="add",
        architecture="riscv",
        description={"Operation": "vd = vs2 + vs1;"},
    )
    intrinsic = IntrinsicRecord(
        name="__riscv_vadd",
        signature="void __riscv_vadd(void)",
        description="vadd.vv: add",
        header="riscv_vector.h",
        architecture="riscv",
        instructions=["vadd.vv"],
        doc_sections={"Notes": "No policy suffix: unmasked, tail agnostic."},
    )
    path = tmp_path / "catalog.db"
    build_sqlite(Catalog([intrinsic], [instruction], [], "2026-01-01T00:00:00+00:00"), path)
    monkeypatch.setattr(cli, "open_db", lambda: open_db(path))
    monkeypatch.setattr(cli, "ensure_runtime", lambda: None)

    result = runner.invoke(app, ["llm", "op", "__riscv_vadd"])
    assert result.exit_code == LLM_EXIT_MATCH, result.output
    assert result.stdout == "vadd.vv (riscv): add\nvd = vs2 + vs1;\n\n"
