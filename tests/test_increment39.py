"""增量 39 stated case：O3 门控接留档 + do 声称机检。

采纳 Mlin 增量 38 审核两点：阈值标注先验线非校准线；分格
粒度预写死。合成 pass 报告只验证机检机制，不构成任何变量
在环境中通过的实证结论。
"""
import unittest

from tanjie.intervention_consistency import (
    FAIL, INSUFFICIENT, PASS, InterventionRecord, check_do_claim,
    evaluate, gate_archive)
from tanjie.runner import run_experiment


def passing_report(variable="held"):
    recs = []
    for value in (0, 1):
        for ctx in ("ep1", "ep2"):
            for i in range(8):
                recs.append(InterventionRecord(
                    target=variable, do_value=value,
                    observed_value=value, context=ctx,
                    outcome=i % 2, non_descendants={"z": i % 2}))
    return evaluate(variable, recs)


class TestGateArchive(unittest.TestCase):
    def test_archive_labels_prior_thresholds_and_granularity(self):
        a = gate_archive()
        self.assertEqual(a["thresholds"]["threshold_kind"],
                         "prior_not_calibrated")
        self.assertEqual(set(a["granularity"]),
                         {"context", "outcome", "non_descendant",
                          "do_value"})
        self.assertIn("conditional_not_do", a["prediction_claim"])

    def test_no_variable_allowed_by_default(self):
        a = gate_archive()
        self.assertEqual(a["do_claims_allowed"], [])
        for var in ("color", "shape", "mass",
                    "hidden_posterior_bin", "held", "position"):
            self.assertFalse(check_do_claim(a, var)["allowed"], var)

    def test_do_claim_rejection_names_verdict(self):
        a = gate_archive()
        self.assertEqual(check_do_claim(a, "color")["verdict"], FAIL)
        self.assertEqual(check_do_claim(a, "held")["verdict"],
                         INSUFFICIENT)
        self.assertEqual(
            check_do_claim(a, "never_submitted")["verdict"],
            INSUFFICIENT)

    def test_only_passing_report_allows_do_claim(self):
        report = passing_report()
        self.assertEqual(report["verdict"], PASS)
        a = gate_archive(extra_reports=[report])
        self.assertEqual(a["do_claims_allowed"], ["held"])
        self.assertTrue(check_do_claim(a, "held")["allowed"])
        # 同一留档中未通过变量仍被拒，不因他人通过而放行
        self.assertFalse(check_do_claim(a, "color")["allowed"])

    def test_failed_report_does_not_allow(self):
        report = passing_report()
        report["verdict"] = FAIL
        a = gate_archive(extra_reports=[report])
        self.assertEqual(a["do_claims_allowed"], [])

    def test_run_experiment_carries_archive(self):
        result = run_experiment("C", master_seed=0,
                                episodes_per_stage=1, max_steps=20)
        a = result["o3_gate_archive"]
        self.assertEqual(a["gate"], "o3_intervention_consistency")
        self.assertEqual(a["do_claims_allowed"], [])
        self.assertEqual(len(a["variable_audit"]), 6)


if __name__ == "__main__":
    unittest.main()
