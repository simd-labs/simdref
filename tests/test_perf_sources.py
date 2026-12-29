"""Tests for the perf_sources ingesters + canonical core table."""

from __future__ import annotations

import shutil
import unittest
from dataclasses import replace
from unittest import mock

from simdref.models import InstructionRecord
from simdref.perf_sources import (
    CANONICAL_CORES,
    PerfRow,
    canonical_core_id,
    core_architecture,
    llvm_scheduling,
    merge_perf_rows,
    parse_llvm_mca_json,
)
from simdref.perf_sources.cores import AARCH64_CORES, RISCV_CORES, CoreSpec, core_for
from simdref.perf_sources.llvm_mca import LLVMMcaError
from simdref.perf_sources.llvm_scheduling import (
    LLVMSchedulingError,
    _rows_by_asm,
    collect_core_schedule,
)

_LLVM_BIN = next(
    (
        {tool: tool + suffix for tool in ("llvm-mc", "llvm-mca")}
        for suffix in ("-23", "-24", "")
        if shutil.which("llvm-mc" + suffix) and shutil.which("llvm-mca" + suffix)
    ),
    None,
)


class CoresTests(unittest.TestCase):
    def test_canonical_roundtrip_for_every_alias(self):
        for core in CANONICAL_CORES:
            for alias in core.aliases:
                self.assertEqual(canonical_core_id(alias), core.canonical_id)

    def test_unknown_returns_none(self):
        self.assertIsNone(canonical_core_id("no-such-cpu"))
        self.assertIsNone(canonical_core_id(""))

    def test_core_architecture(self):
        self.assertEqual(core_architecture("neoverse-n1"), "aarch64")
        self.assertEqual(core_architecture("x60"), "riscv")
        self.assertIsNone(core_architecture("nope"))

    def test_canonical_cores_cover_x86_aarch64_riscv(self):
        arches = {c.architecture for c in CANONICAL_CORES}
        self.assertEqual(arches, {"aarch64", "riscv", "x86"})

    def test_no_core_borrows_the_model_of_another_core(self):
        # LLVM times these cores. x60 took the X280 model, c908 and c910 took Nanhu.
        cpus = [core.llvm_cpu for core in AARCH64_CORES + RISCV_CORES]
        self.assertEqual(sorted(set(cpus)), sorted(cpus))
        self.assertEqual(core_for("x60").llvm_cpu, "spacemit-x60")
        self.assertIsNone(core_for("c910"))

    def test_x86_core_aliases_resolve(self):
        # Canonical ids use uops.info short codes; aliases cover LLVM
        # -march names and marketing names (case-insensitive).
        self.assertEqual(canonical_core_id("sapphirerapids"), "EMR")
        self.assertEqual(canonical_core_id("sapphire-rapids"), "EMR")
        self.assertEqual(canonical_core_id("SPR"), "EMR")
        self.assertEqual(canonical_core_id("skylake-x"), "SKX")
        self.assertEqual(canonical_core_id("skylake-avx512"), "SKX")
        self.assertEqual(canonical_core_id("zen4"), "ZEN4")
        self.assertEqual(canonical_core_id("znver5"), "ZEN5")
        self.assertEqual(core_architecture("EMR"), "x86")
        self.assertEqual(core_architecture("ZEN4"), "x86")


class MergeTests(unittest.TestCase):
    def _record(self, arch: str, mnemonic: str, form: str = "") -> InstructionRecord:
        return InstructionRecord(
            mnemonic=mnemonic,
            form=form,
            summary="",
            architecture=arch,
            isa=[],
        )

    def test_attaches_row_to_matching_record(self):
        record = self._record("arm", "FMLA")
        row = PerfRow(
            mnemonic="FMLA",
            core="neoverse-n1",
            source="llvm-mca",
            source_kind="modeled",
            source_version="18.1.0",
            architecture="arm",
            latency="4",
            cpi="0.5",
            citation_url="https://example/cite",
        )
        written = merge_perf_rows([record], [row])
        self.assertEqual(written, 1)
        entry = record.arch_details["neoverse-n1"]
        self.assertEqual(entry["source"], "llvm-mca")
        self.assertEqual(entry["source_kind"], "modeled")
        self.assertEqual(entry["latencies"], [{"cycles": "4"}])
        self.assertEqual(entry["measurement"], {"TP": "0.5", "TP_loop": "0.5"})
        self.assertEqual(entry["citation_url"], "https://example/cite")

    def test_does_not_overwrite_existing_by_default(self):
        record = self._record("arm", "FMLA")
        record.arch_details["neoverse-n1"] = {
            "source_kind": "measured",
            "latencies": [{"cycles": "3"}],
        }
        row = PerfRow(
            mnemonic="FMLA",
            core="neoverse-n1",
            source="llvm-mca",
            source_kind="modeled",
            source_version="18.1.0",
            architecture="arm",
            latency="99",
        )
        written = merge_perf_rows([record], [row])
        self.assertEqual(written, 0)
        self.assertEqual(record.arch_details["neoverse-n1"]["source_kind"], "measured")

    def test_overwrite_flag_replaces(self):
        record = self._record("arm", "FMLA")
        record.arch_details["neoverse-n1"] = {"source_kind": "modeled"}
        row = PerfRow(
            mnemonic="FMLA",
            core="neoverse-n1",
            source="llvm-mca",
            source_kind="measured",
            source_version="llvm-mca@abc",
            architecture="arm",
            latency="3",
        )
        merge_perf_rows([record], [row], overwrite=True)
        self.assertEqual(record.arch_details["neoverse-n1"]["source_kind"], "measured")

    def test_form_match_narrows_to_one_variant(self):
        a = self._record("arm", "FMLA", form="FMLA V0.4S, V1.4S, V2.4S")
        b = self._record("arm", "FMLA", form="FMLA V0.2D, V1.2D, V2.2D")
        row = PerfRow(
            mnemonic="FMLA",
            core="neoverse-n1",
            source="llvm-mca",
            source_kind="measured",
            source_version="llvm-mca@abc",
            architecture="arm",
            form="FMLA V0.4S, V1.4S, V2.4S",
            latency="4",
        )
        merge_perf_rows([a, b], [row])
        self.assertIn("neoverse-n1", a.arch_details)
        self.assertNotIn("neoverse-n1", b.arch_details)

    def test_missing_mnemonic_is_noop(self):
        record = self._record("arm", "FMLA")
        row = PerfRow(
            mnemonic="UNKNOWN",
            core="neoverse-n1",
            source="x",
            source_kind="measured",
            source_version="v",
            architecture="arm",
        )
        written = merge_perf_rows([record], [row])
        self.assertEqual(written, 0)


class LLVMMcaParseTests(unittest.TestCase):
    def _core(self) -> CoreSpec:
        return next(c for c in CANONICAL_CORES if c.canonical_id == "neoverse-n1")

    def test_parses_latency_and_ipc(self):
        payload = {
            "CodeRegions": [
                {
                    "Instructions": [{"Latency": 4, "Opcode": "fmla"}],
                    "SummaryView": {"IPC": 2.0},
                }
            ]
        }
        row = parse_llvm_mca_json(payload, core=self._core(), mnemonic="FMLA", mca_version="18.1.0")
        self.assertIsNotNone(row)
        assert row is not None
        self.assertEqual(row.latency, "4")
        self.assertEqual(row.cpi, "0.5")
        self.assertEqual(row.source_kind, "modeled")
        self.assertEqual(row.core, "neoverse-n1")

    def test_missing_regions_returns_none(self):
        self.assertIsNone(
            parse_llvm_mca_json({}, core=self._core(), mnemonic="X", mca_version="18.0")
        )
        self.assertIsNone(
            parse_llvm_mca_json(
                {"CodeRegions": []}, core=self._core(), mnemonic="X", mca_version="18.0"
            )
        )


class LLVMSchedulingTests(unittest.TestCase):
    """Tests the catalog encoding → mc → mca pipeline."""

    def _core(self, canonical: str = "neoverse-n1") -> CoreSpec:
        return next(c for c in CANONICAL_CORES if c.canonical_id == canonical)

    def _rows(self, payload: dict, asm_lines: list[str]) -> list[PerfRow]:
        payload["CodeRegions"][0]["Instructions"] = asm_lines
        return list(_rows_by_asm(payload, core=self._core(), mca_version="22.1.3").values())

    def test_rows_by_asm_joins_asm_and_info(self):
        payload = {
            "CodeRegions": [
                {
                    "InstructionInfoView": {
                        "InstructionList": [
                            {"Latency": 2, "RThroughput": 0.5},
                            {"Latency": 1, "RThroughput": 0.333},
                            {"Latency": 4, "RThroughput": 0.5},
                        ]
                    },
                }
            ]
        }
        asm_lines = [
            "\tfadd\tv0.4s, v1.4s, v2.4s",
            "\tadd\tx0, x1, x2",
            "\tfmla\tv0.4s, v1.4s, v2.4s",
        ]
        rows = self._rows(payload, asm_lines)
        self.assertEqual(len(rows), 3)
        mnemonics = {row.mnemonic for row in rows}
        self.assertEqual(mnemonics, {"fadd", "add", "fmla"})
        fadd = next(r for r in rows if r.mnemonic == "fadd")
        self.assertEqual(fadd.latency, "2")
        self.assertEqual(fadd.cpi, "0.5")
        self.assertEqual(fadd.core, "neoverse-n1")
        self.assertEqual(fadd.source_kind, "modeled")
        self.assertEqual(fadd.architecture, "arm")

    def test_unknown_latency_is_no_number(self):
        # LLVM gives the latency -1 to mrs on apple-m1 and prints it unsigned.
        info = {"Latency": 4294967295, "RThroughput": 0.25}
        payload = {"CodeRegions": [{"InstructionInfoView": {"InstructionList": [info]}}]}
        row = self._rows(payload, ["\tmrs\tx0, NZCV"])[0]
        self.assertEqual((row.latency, row.cpi), ("", "0.25"))
        self.assertNotIn("latencies", row.as_arch_details_entry())
        known = replace(row, latency="2")
        self.assertEqual(llvm_scheduling._span([known, row]).latency, "")
        compressed = parse_llvm_mca_json(
            payload, core=self._core(), mnemonic="mrs", mca_version="23"
        )
        self.assertEqual(compressed.latency, "")

    def test_rows_by_asm_populates_uops_ports_and_kind(self):
        payload = {
            "TargetInfo": {
                "Resources": [
                    "N1UnitV0",
                    "N1UnitV1",
                    "N1UnitV01",
                    "N1UnitL01",
                ]
            },
            "CodeRegions": [
                {
                    "InstructionInfoView": {
                        "InstructionList": [
                            {
                                "Latency": 3,
                                "RThroughput": 0.5,
                                "NumMicroOpcodes": 1,
                                "mayLoad": False,
                                "mayStore": False,
                            },
                            {
                                "Latency": 4,
                                "RThroughput": 1.0,
                                "NumMicroOpcodes": 2,
                                "mayLoad": True,
                                "mayStore": False,
                            },
                        ]
                    },
                    "ResourcePressureView": {
                        "ResourcePressureInfo": [
                            {"InstructionIndex": 0, "ResourceIndex": 0, "ResourceUsage": 0.5},
                            {"InstructionIndex": 0, "ResourceIndex": 1, "ResourceUsage": 0.5},
                            {"InstructionIndex": 0, "ResourceIndex": 2, "ResourceUsage": 0.0},
                            {"InstructionIndex": 1, "ResourceIndex": 3, "ResourceUsage": 1.0},
                        ]
                    },
                }
            ],
        }
        asm_lines = [
            "\tfadd\tv0.4s, v1.4s, v2.4s",
            "\tldr\tq0, [x1]",
        ]
        rows = self._rows(payload, asm_lines)
        self.assertEqual(len(rows), 2)
        fadd = next(r for r in rows if r.mnemonic == "fadd")
        self.assertEqual(fadd.extra_measurement["uops"], "1")
        self.assertEqual(fadd.extra_measurement["ports"], "0.50*V0 0.50*V1")
        self.assertNotIn("kind", fadd.extra_measurement)
        ldr = next(r for r in rows if r.mnemonic == "ldr")
        self.assertEqual(ldr.extra_measurement["uops"], "2")
        self.assertEqual(ldr.extra_measurement["ports"], "1.00*L01")
        self.assertEqual(ldr.extra_measurement["kind"], "load")

    def test_rows_by_asm_risc_v_passes_through_resource_names(self):
        payload = {
            "TargetInfo": {"Resources": ["SiFive7ALU"]},
            "CodeRegions": [
                {
                    "InstructionInfoView": {
                        "InstructionList": [
                            {"Latency": 1, "RThroughput": 1.0, "NumMicroOpcodes": 1},
                        ]
                    },
                    "ResourcePressureView": {
                        "ResourcePressureInfo": [
                            {"InstructionIndex": 0, "ResourceIndex": 0, "ResourceUsage": 1.0},
                        ]
                    },
                }
            ],
        }
        rows = self._rows(payload, ["\tadd\tx1, x1, x2"])
        self.assertEqual(rows[0].extra_measurement["ports"], "1.00*SiFive7ALU")

    def test_rows_by_asm_normalises_sub_unit_resource_names(self):
        # llvm-mca encodes sub-units of a replicated resource with
        # non-printable suffix bytes (``N1UnitD.\x00``); these must
        # become ``D0`` / ``D1`` so the port column stays readable.
        payload = {
            "TargetInfo": {
                "Resources": [
                    "N1UnitD.\x00",
                    "N1UnitD.\x01",
                ]
            },
            "CodeRegions": [
                {
                    "InstructionInfoView": {
                        "InstructionList": [
                            {"Latency": 1, "RThroughput": 1.0, "NumMicroOpcodes": 2},
                        ]
                    },
                    "ResourcePressureView": {
                        "ResourcePressureInfo": [
                            {"InstructionIndex": 0, "ResourceIndex": 0, "ResourceUsage": 1.0},
                            {"InstructionIndex": 0, "ResourceIndex": 1, "ResourceUsage": 1.0},
                        ]
                    },
                }
            ],
        }
        rows = self._rows(payload, ["\tadd\tx1, x1, x2"])
        self.assertEqual(rows[0].extra_measurement["ports"], "1.00*D0 1.00*D1")

    def test_rows_by_asm_writes_tp_loop_into_arch_details(self):
        payload = {
            "TargetInfo": {"Resources": ["N1UnitV0"]},
            "CodeRegions": [
                {
                    "InstructionInfoView": {
                        "InstructionList": [
                            {"Latency": 2, "RThroughput": 0.5, "NumMicroOpcodes": 1},
                        ]
                    },
                    "ResourcePressureView": {
                        "ResourcePressureInfo": [
                            {"InstructionIndex": 0, "ResourceIndex": 0, "ResourceUsage": 0.5},
                        ]
                    },
                }
            ],
        }
        rows = self._rows(payload, ["\tfadd\tv0.4s, v1.4s, v2.4s"])
        entry = rows[0].as_arch_details_entry()
        # CPI must land under ``TP_loop`` (the key the measurement table
        # renders as the "CPI" column); ``TP`` stays as a compatibility
        # duplicate for older consumers.
        self.assertEqual(entry["measurement"]["TP_loop"], "0.5")
        self.assertEqual(entry["measurement"]["TP"], "0.5")
        self.assertEqual(entry["measurement"]["uops"], "1")
        self.assertEqual(entry["measurement"]["ports"], "0.50*V0")
        self.assertEqual(entry["source_kind"], "modeled")

    def _form(self, arch: str, form: str, mask: int, match: int) -> InstructionRecord:
        return InstructionRecord(
            mnemonic=form.partition(" ")[0],
            form=form,
            summary="",
            architecture=arch,
            enc_bits=32,
            enc_mask=mask,
            enc_match=match,
        )

    @unittest.skipUnless(_LLVM_BIN, "needs llvm-mc and llvm-mca")
    def test_each_form_gets_the_timing_of_its_own_encoding(self):
        # One mnemonic, three units: the values of Neoverse V2 guide issue 3.0.
        records = [
            self._form("arm", "ADD (Xd, Xn, Xm)", 0xFF200000, 0x8B000000),
            self._form("arm", "ADD (V0.4S, V1.4S, V2.4S)", 0xBF20FC00, 0x0E208400),
            self._form("arm", "ADD (Z0.4S, P0/M, Z0.4S, Z2.4S)", 0xFF3FE000, 0x04000000),
            self._form("arm", "FMLA (V0.4S, V1.4S, V2.4S)", 0xBFA0FC00, 0x0E20CC00),
            # Only the random words decode as this load and reach the slow predicate AND.
            self._form("arm", "LDR (Xt, [Xn, Xm])", 0xFFE00C00, 0xF8600800),
            self._form("arm", "AND (P0.B, P0/Z, P1.B, P2.B)", 0xFFF0C210, 0x25004000),
        ]
        rows = self._schedule("neoverse-v2", records)
        self.assertEqual(
            {row.form: (row.latency, row.cpi) for row in rows},
            {
                # "add x0, x1, x2" is 1 cycle, "add x0, x1, x2, lsl #7" is 2.
                "ADD (Xd, Xn, Xm)": ("1-2", "0.167-0.5"),
                "ADD (V0.4S, V1.4S, V2.4S)": ("2", "0.25"),
                "ADD (Z0.4S, P0/M, Z0.4S, Z2.4S)": ("2", "0.25"),
                "FMLA (V0.4S, V1.4S, V2.4S)": ("4", "0.25"),
                "LDR (Xt, [Xn, Xm])": ("4", "0.333"),
                "AND (P0.B, P0/Z, P1.B, P2.B)": ("1-2", "1"),
            },
        )
        # Neoverse N1 has no SVE, so the SVE form stays without a value.
        forms = [row.form for row in self._schedule("neoverse-n1", records)]
        self.assertEqual(forms, [r.form for r in records if "P0" not in r.form])

    @unittest.skipUnless(_LLVM_BIN, "needs llvm-mc and llvm-mca")
    def test_form_spans_the_timing_of_its_encodings(self):
        # Without the random words, so each value shows that a word of _FILLS reaches it.
        mul = self._form("arm", "MUL (V0.4S, V1.4S, V2.4S)", 0xBF20FC00, 0x0E209C00)
        fdiv = self._form("arm", "FDIV (V0.4S, V1.4S, V2.4S)", 0xBFA0FC00, 0x2E20FC00)
        cmpgt = self._form("arm", "CMPGT (P0.4S, P0/Z, Z1.4S, Z2.4S)", 0xFF20E010, 0x24008010)
        with mock.patch.object(llvm_scheduling, "_RANDOM_FILLS", 0):
            rows = [
                *self._schedule("neoverse-n1", [mul]),
                *self._schedule("neoverse-v2", [fdiv, cmpgt]),
            ]
        self.assertEqual(
            [(row.latency, row.cpi) for row in rows],
            [
                ("2-5", "0.5-2"),  # mul .8b is 2 cycles, .4s is 5
                ("10-15", "2.5-7"),  # fdiv .2s to .2d
                ("4-5", "1"),  # 5 only where Pd is also Pg
            ],
        )
        self.assertNotIn("ports", rows[0].extra_measurement)

    @unittest.skipUnless(_LLVM_BIN, "needs llvm-mc and llvm-mca")
    def test_form_after_a_movprfx_keeps_its_row(self):
        # The assembler rejects MOVZ directly after MOVPRFX.
        records = [
            self._form("arm", "MOVPRFX (Z0, Z1)", 0xFFFFFC00, 0x0420BC00),
            self._form("arm", "MOVZ (Xd, #imm)", 0xFF800000, 0xD2800000),
        ]
        rows = self._schedule("neoverse-v2", records)
        self.assertEqual([row.form for row in rows], [record.form for record in records])

    @unittest.skipUnless(_LLVM_BIN, "needs llvm-mc and llvm-mca")
    def test_rvv_rows_are_for_lmul_1_and_cover_the_policy_variants(self):
        encoded = self._form("riscv", "vfadd.vv", 0xFC00707F, 0x00001057)
        variant = self._form("riscv", "vfadd.vv [masked]", 0, 0)
        rows = self._schedule("sifive-x280", [encoded, variant])
        # VLEN 512 on a 256-bit datapath: two cycles for one register.
        self.assertEqual(
            [(row.form, row.cpi) for row in rows], [("vfadd.vv", "2"), ("vfadd.vv [masked]", "2")]
        )
        # llvm-mca has no timing for sret, and vfadd.vv behind it still has LMUL 1.
        sret = self._form("riscv", "sret", 0xFFFFFFFF, 0x10200073)
        self.assertEqual(self._schedule("sifive-x280", [sret, encoded]), rows[:1])

    def _schedule(self, core: str, records: list[InstructionRecord]) -> list[PerfRow]:
        return collect_core_schedule(
            self._core(core),
            records,
            mca_version="test",
            executable_mc=_LLVM_BIN["llvm-mc"],
            executable_mca=_LLVM_BIN["llvm-mca"],
        )

    @unittest.skipUnless(_LLVM_BIN, "needs llvm-mc and llvm-mca")
    def test_word_that_decodes_to_another_instruction_gives_no_row(self):
        # The c.flw encoding is c.ld on riscv64.
        flw = self._form("riscv", "c.flw", 0xE003, 0x6000)
        add = self._form("riscv", "c.add", 0xF003, 0x9002)
        flw.enc_bits = add.enc_bits = 16
        rows = self._schedule("sifive-x280", [flw, add])
        self.assertEqual([(row.form, row.cpi) for row in rows], [("c.add", "0.5")])

    def test_no_schedulable_form_raises(self):
        with (
            mock.patch.object(llvm_scheduling, "_run_disassemble", return_value={}),
            self.assertRaises(LLVMSchedulingError),
        ):
            collect_core_schedule(
                self._core(), [self._form("arm", "ADD", 0xFF200000, 0x8B000000)], mca_version="v"
            )

    def test_llvm_mca_error_type_exists(self):
        self.assertTrue(issubclass(LLVMMcaError, RuntimeError))


if __name__ == "__main__":
    unittest.main()
