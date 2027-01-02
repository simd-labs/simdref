"""AARCHMRS ISA labels: SVE and SME groups must not pick up NEON."""

from __future__ import annotations

import unittest

from simdref.arm_instructions import _infer_aarchmrs_isa, _refine_isa


class InferIsaTests(unittest.TestCase):
    def test_sve_fp_group_is_sve_only(self):
        self.assertEqual(
            _infer_aarchmrs_isa(["A64", "A64", "sve", "sve_fp_pred", "sve_fp_2op_p_zds"]),
            ["SVE"],
        )

    def test_sme_sve_fp_group_keeps_sme_sve(self):
        self.assertEqual(
            _infer_aarchmrs_isa(
                ["A64", "A64", "sme", "mortlach_multi_sve_4", "mortlach_multi2_narrow_fp_cvrt"]
            ),
            ["SME", "SVE"],
        )

    def test_simd_dp_group_stays_neon(self):
        self.assertEqual(_infer_aarchmrs_isa(["A64", "A64", "simd_dp", "asimdsame"]), ["NEON"])

    def test_asimd_group_stays_neon(self):
        self.assertEqual(_infer_aarchmrs_isa(["A64", "A64", "asimd", "asimddiff"]), ["NEON"])

    def test_features_correct_the_group_label(self):
        def feature(name):
            return {
                "_type": "AST.Function",
                "name": "IsFeatureImplemented",
                "arguments": [{"_type": "AST.Identifier", "value": name}],
            }

        def either(a, b):
            return {"_type": "AST.BinaryOp", "op": "||", "left": feature(a), "right": feature(b)}

        self.assertEqual(_refine_isa(["A64"], [feature("FEAT_AdvSIMD")]), ["NEON"])
        self.assertEqual(_refine_isa(["A64"], [feature("FEAT_MTE")]), ["A64"])
        self.assertEqual(_refine_isa(["SVE"], [either("FEAT_SVE2", "FEAT_SME")]), ["SVE2"])
        self.assertEqual(_refine_isa(["SVE"], [either("FEAT_SVE", "FEAT_SME")]), ["SVE"])
        self.assertEqual(_refine_isa(["SME"], [feature("FEAT_SME2p1")]), ["SME2"])
        self.assertEqual(_refine_isa(["SME", "SVE"], [feature("FEAT_SME2")]), ["SME2"])
        self.assertEqual(
            _refine_isa(["SME"], [either("FEAT_SME2", "FEAT_SVE2p1")]), ["SME2", "SVE2"]
        )


if __name__ == "__main__":
    unittest.main()
