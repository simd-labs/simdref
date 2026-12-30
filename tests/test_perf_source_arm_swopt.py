"""Tests for the Arm Neoverse software optimization guide parser."""

from __future__ import annotations

import unittest
from pathlib import Path

from simdref.models import InstructionRecord
from simdref.perf_sources.arm_swopt import (
    CPUS,
    load_vendored,
    parse_groups,
    parse_text,
)
from simdref.perf_sources.cores import canonical_core_id
from simdref.perf_sources.merge import SOURCE_ARM_SWOPT, merge_perf_rows

_FIXTURES = Path(__file__).parent / "fixtures" / "arm_swopt"


def _parse_groups(name: str):
    return parse_groups((_FIXTURES / name).read_text())


class ParseGroupsTests(unittest.TestCase):
    def test_v2_alu_basic_row(self):
        rows = _parse_groups("v2-sample.txt")
        alu = next(r for r in rows if r["group"] == "ALU, basic")
        self.assertEqual(alu["latency"], "1")
        self.assertEqual(alu["throughput"], "6")
        self.assertEqual(alu["pipelines"], "I")
        self.assertEqual(
            alu["mnemonics"],
            ["ADD", "ADC", "AND", "BIC", "EON", "EOR", "ORN", "ORR", "SUB", "SBC"],
        )

    def test_v2_asimd_wrapped_row(self):
        rows = _parse_groups("v2-sample.txt")
        asimd = next(r for r in rows if r["group"] == "ASIMD arith, basic")
        self.assertEqual(asimd["latency"], "2")
        self.assertEqual(asimd["throughput"], "4")
        self.assertEqual(asimd["pipelines"], "V")
        self.assertEqual(
            asimd["mnemonics"],
            [
                "ABS",
                "ADD",
                "NEG",
                "SADDL(2)",
                "SADDW(2)",
                "SHADD",
                "SHSUB",
                "SSUBL(2)",
                "SSUBW(2)",
                "SUB",
                "UADDL(2)",
                "UADDW(2)",
                "UHADD",
                "UHSUB",
                "USUBL(2)",
                "USUBW(2)",
            ],
        )

    def test_n1_group_name_wraps_after_mnemonics(self):
        rows = _parse_groups("n1-sample.txt")
        groups = {r["group"]: r for r in rows}
        row = groups["ASIMD arith, reduce, 4H/4S"]
        self.assertEqual(row["latency"], "3")
        self.assertEqual(row["throughput"], "1")
        self.assertEqual(row["pipelines"], "V1")
        self.assertEqual(row["mnemonics"], ["ADDV", "SADDLV", "UADDLV"])
        # Fractional throughput: 1/2 instruction per cycle.
        self.assertEqual(groups["ASIMD arith, reduce, 16B"]["throughput"], "1/2")

    def test_perf_row_fields(self):
        rows = parse_text((_FIXTURES / "n1-sample.txt").read_text(), "neoverse-n1")
        addv = next(
            r
            for r in rows
            if r.extra_measurement["instruction_group"] == "ASIMD arith, reduce, 4H/4S"
            and r.mnemonic == "ADDV"
        )
        self.assertEqual(addv.core, "neoverse-n1")
        self.assertEqual(addv.source, SOURCE_ARM_SWOPT)
        self.assertEqual(addv.source_kind, "modeled")
        self.assertEqual(addv.source_version, "Issue 4.0")
        self.assertEqual(addv.architecture, "arm")
        self.assertEqual(addv.latency, "3")
        self.assertEqual(addv.cpi, "1")
        self.assertEqual(addv.applies_to, "mnemonic")
        self.assertEqual(addv.extra_measurement["pipelines"], "V1")
        frac = next(
            r
            for r in rows
            if r.extra_measurement["instruction_group"] == "ASIMD arith, reduce, 16B"
            and r.mnemonic == "ADDV"
        )
        self.assertEqual(frac.cpi, "2")


class VendoredTests(unittest.TestCase):
    def test_every_vendored_cpu_resolves_to_a_core(self):
        known = {c.cpu for c in CPUS if canonical_core_id(c.cpu) is not None}
        self.assertIn("neoverse-v2", known)
        # Every guide CPU now has a core id, so no group is dropped.
        self.assertEqual([c.cpu for c in CPUS if canonical_core_id(c.cpu) is None], [])

    def test_load_vendored_returns_rows(self):
        rows = load_vendored()
        self.assertGreater(len(rows), 1000)
        for row in rows:
            self.assertEqual(row.source, SOURCE_ARM_SWOPT)
            self.assertEqual(row.architecture, "arm")
            self.assertIsNotNone(canonical_core_id(row.core))
            self.assertIn("pipelines", row.extra_measurement)
        cores = {row.core for row in rows}
        self.assertEqual(
            cores,
            {
                "neoverse-v1",
                "neoverse-v2",
                "neoverse-v3",
                "neoverse-v3ae",
                "neoverse-e1",
                "neoverse-n1",
                "neoverse-n2",
                "neoverse-n3",
            },
        )


# syntax, Arm encoding group, core, llvm-mca timing, merged timing, guide group.
# No guide group means that the form keeps the llvm-mca value and label.
_FORMS = [
    # One group fits the form, or all groups that fit agree.
    ("SSRA (D<d>, D<n>, #<shift>)", "asisdshf", "n1", "2 0.5", "4 1", "ASIMD shift accumulate"),
    ("FADD (<Dd>, <Dn>, <Dm>)", "floatdp2", "e1", "6 1", "4 0.5", "FP arithmetic"),
    (
        "CCMP (<Wn>, <Wm>, #<nzcv>, <cond>)",
        "condcmp_reg",
        "n2",
        "1 0.333",
        "1 0.25",
        "Conditional compare",
    ),
    (
        "LDPSW (<Xt1>, <Xt2>, [<Xn|SP>], #<imm>)",
        "ldstpair_post",
        "n2",
        "5 5",
        "5 1",
        "Load pair, signed immed offset, signed words",
    ),
    (
        "STUR (<Dt>, [<Xn|SP>{, #<simm>}])",
        "ldst_unscaled",
        "e1",
        "4 1",
        "1 1",
        "Store vector reg, unscaled immed",
    ),
    # Two groups for the two variants (reg != lr, reg == lr) agree.
    (
        "BLR (<Xn>)",
        "branch_reg",
        "n1",
        "1 1",
        "2 1",
        "Branch and link, register (reg != lr)",
    ),
    # The guide spells SQSHRUN(2) and FCMP{E}.
    (
        "SQSHRUN (<Vb><d>, <Va><n>, #<shift>)",
        "asisdshf",
        "n1",
        "2 0.5",
        "4 1",
        "ASIMD shift by immed, complex",
    ),
    ("FCMPE (<Dn>, <Dm>)", "floatcmp", "e1", "6 1", "1 0.5", "FP compare"),
    # The ASIMD group has the llvm-mca timing, the SVE group has not.
    (
        "USDOT (<Zda>.S, <Zn>.B, <Zm>.B)",
        "sve_intx_mixed_dot",
        "v1",
        "3 0.25",
        "3 0.5",
        "Dot product, 8 bit, using signed and unsigned integers",
    ),
    # The guide has only an ASIMD group for MVN and a predicate group for TRN1.
    ("MVN (<Wd>, <Wm>{, <shift> #<amount>})", "log_shift", "n1", "1 0.333", "1 0.333", None),
    ("MVN (<Wd>, <Wm>{, <shift> #<amount>})", "log_shift", "n1", "2 0.5", "2 0.5", None),
    (
        "TRN1 (<Zd>.<T>, <Zn>.<T>, <Zm>.<T>)",
        "sve_int_perm_bin_perm_zz",
        "v1",
        "2 0.5",
        "2 0.5",
        None,
    ),
    (
        "TRN1 (<Pd>.<T>, <Pn>.<T>, <Pm>.<T>)",
        "sve_int_perm_bin_perm_pp",
        "v1",
        "9 9",
        "2 1",
        "Predicate transpose",
    ),
    # Basic and shifted forms have two timings.
    ("ADD (<Wd>, <Wn>, <Wm>{, <shift> #<amount>})", "addsub_shift", "n2", "9 9", "9 9", None),
    # The guide gives "5 to 18", llvm-mca a range or a free variant.
    ("MADD (<Wd>, <Wn>, <Wm>, <Wa>)", "dp_3src", "e1", "4 1", "4 1", None),
    ("CMPEQ (<Pd>.<T>, <Pg>/Z, <Zn>.<T>, <Zm>.<T>)", "sve_int_cmp_0", "v3", "2-3 1", "2-3 1", None),
    (
        "DECB (<Xdn>{, <pattern>{, MUL #<imm>}})",
        "sve_int_pred_pattern_a",
        "v2",
        "2 0.25-0.5",
        "2 0.25-0.5",
        None,
    ),
    ("PFALSE (<Pd>.B)", "sve_int_pfalse", "n3", "0 0.2", "0 0.2", None),
    # Joined names: "ASIMD arith ASIMD arith", "Flag manipulation instructions Insert
    # Random Tag" and "Arithmetic, shift and accumulate SRSRA, URSRA,".
    ("ABS (D<d>, D<n>)", "asisdmisc", "e1", "6 1", "6 1", None),
    ("IRG (<Xd|SP>, <Xn|SP>{, <Xm>})", "dp_2src", "v2", "2 0.5", "2 0.5", None),
    ("SSRA (<Zda>.<T>, <Zn>.<T>, #<const>)", "sve_intx_sra", "n2", "9 9", "9 9", None),
    # One group for a variant: 64x64 is not the 8x8 form, F16 to F32 is not F64 to F32.
    ("PMULL{2} (<Vd>.<Ta>, <Vn>.<Tb>, <Vm>.<Tb>)", "asimddiff", "e1", "6 1", "6 1", None),
    ("FCVTNT (<Zd>.S, <Pg>/M, <Zn>.D)", "sve_fp_fcvt2", "n3", "3 1", "3 1", None),
    # The N2 guide states two instructions per cycle on the one unit V0.
    ("INCD (<Zdn>.D{, <pattern>{, MUL #<imm>}})", "sve_int_countvlv1", "n2", "2 1", "2 1", None),
]


class GuideTimingTests(unittest.TestCase):
    def _merge(self, syntax: str, group: str, core: str, timing: str, **metadata: str):
        latency, cpi = timing.split()
        record = InstructionRecord(
            mnemonic=syntax.split()[0].partition("{")[0],
            form=syntax,
            summary="test",
            architecture="arm",
            enc_mask=0xFFE0FC00,
            metadata={"syntax": syntax, "group": group, **metadata},
            arch_details={
                f"neoverse-{core}": {
                    "source": "llvm-mca",
                    "latencies": [{"cycles": latency}],
                    "measurement": {"TP_loop": cpi, "TP": cpi},
                }
            },
        )
        merge_perf_rows([record], self.rows)
        # A core with no llvm-mca slot gets no guide value.
        self.assertEqual(list(record.arch_details), [f"neoverse-{core}"])
        slot = record.arch_details[f"neoverse-{core}"]
        measurement = slot["measurement"]
        merged = f"{slot['latencies'][0]['cycles']} {measurement['TP_loop']}"
        return merged, measurement.get("instruction_group"), slot["source"]

    @classmethod
    def setUpClass(cls):
        cls.rows = load_vendored()

    def test_guide_timing_wins_only_without_a_doubt(self):
        for syntax, group, core, model, merged, guide in _FORMS:
            with self.subTest(syntax=syntax, core=core, model=model):
                source = SOURCE_ARM_SWOPT if guide else "llvm-mca"
                self.assertEqual(self._merge(syntax, group, core, model), (merged, guide, source))

    def test_alias_keeps_its_model_timing(self):
        # MOV Wd, Vn.S[0] is UMOV, the guide lists MOV with the vector logicals.
        form = ("MOV (<Wd>, <Vn>.S[<index>])", "asimdins", "v2", "2 1")
        alias = self._merge(*form, aliasof="UMOV (<Wd>, <Vn>.<Ts>[<index>])")
        self.assertEqual(alias, ("2 1", None, "llvm-mca"))


if __name__ == "__main__":
    unittest.main()
