"""增量 40 stated case：O3 报告绑定来源记录，门控重算不采信自报。

Mlin 增量 39 审核点名假绿面：extra_reports 只带 verdict 即可进
do_claims_allowed。本增量前实测伪造 {"variable": "color",
"verdict": "pass"} 能放行 color 的 do 声称。修复后：报告须携
带来源 records + records_digest，gate_archive 校验摘要并从
记录重算 verdict；缺记录/摘要不符/自报与重算不一致具名拒绝。
合成记录只验证机检机制，不构成任何变量通过的实证结论；摘要
不证明记录来自真实环境运行。
"""
import copy
import unittest

from tanjie.intervention_consistency import (
    FAIL, PASS, InterventionRecord, check_do_claim, evaluate,
    gate_archive, records_digest)
from tests.test_increment39 import passing_report


class TestReportBinding(unittest.TestCase):
    def test_forged_verdict_only_report_rejected(self):
        a = gate_archive(extra_reports=[
            {"variable": "color", "verdict": "pass"}])
        self.assertEqual(a["do_claims_allowed"], [])
        self.assertFalse(check_do_claim(a, "color")["allowed"])
        self.assertEqual(len(a["rejected_reports"]), 1)
        self.assertIn("missing_source_records",
                      a["rejected_reports"][0]["reason"])
        self.assertIn("送审报告被拒",
                      check_do_claim(a, "color")["reason"])

    def test_genuine_passing_report_still_allowed(self):
        report = passing_report()
        self.assertEqual(report["records_digest"],
                         records_digest(report["records"]))
        a = gate_archive(extra_reports=[report])
        self.assertEqual(a["do_claims_allowed"], ["held"])
        self.assertEqual(a["rejected_reports"], [])
        self.assertTrue(check_do_claim(a, "held")["allowed"])

    def test_tampered_records_digest_mismatch_rejected(self):
        report = passing_report()
        report["records"][0]["outcome"] = ["int", 999]
        a = gate_archive(extra_reports=[report])
        self.assertEqual(a["do_claims_allowed"], [])
        self.assertIn("records_digest_mismatch",
                      a["rejected_reports"][0]["reason"])

    def test_claimed_verdict_mismatch_rejected(self):
        # 记录本身只够 insufficient，自报 pass（摘要自洽）仍被拒：
        # 重算说了算。
        recs = [InterventionRecord(
            target="held", do_value=1, observed_value=1,
            context="ep1", outcome=0, non_descendants={"z": 0})]
        report = evaluate("held", recs)
        self.assertNotEqual(report["verdict"], PASS)
        report["verdict"] = PASS
        a = gate_archive(extra_reports=[report])
        self.assertEqual(a["do_claims_allowed"], [])
        rej = a["rejected_reports"][0]
        self.assertIn("verdict_mismatch", rej["reason"])
        self.assertEqual(rej["claimed_verdict"], PASS)
        self.assertNotEqual(rej["recomputed_verdict"], PASS)

    def test_record_target_mismatch_rejected(self):
        report = passing_report(variable="held")
        report["variable"] = "color"  # 拿 held 的记录冒充 color
        a = gate_archive(extra_reports=[report])
        self.assertEqual(a["do_claims_allowed"], [])
        self.assertIn("record_target_mismatch",
                      a["rejected_reports"][0]["reason"])

    def test_one_failing_report_blocks_same_variable(self):
        good = passing_report()
        bad_recs = []
        for value in (0, 1):
            for ctx in ("ep1", "ep2"):
                for i in range(8):
                    bad_recs.append(InterventionRecord(
                        target="held", do_value=value,
                        observed_value=1 - value,  # compliance 全错
                        context=ctx, outcome=i % 2,
                        non_descendants={"z": i % 2}))
        bad = evaluate("held", bad_recs)
        self.assertEqual(bad["verdict"], FAIL)
        a = gate_archive(extra_reports=[good, bad])
        self.assertEqual(a["do_claims_allowed"], [])
        self.assertFalse(check_do_claim(a, "held")["allowed"])

    def test_submitted_reports_are_recomputed_not_claimed(self):
        report = passing_report()
        claimed = copy.deepcopy(report)
        claimed["note"] = "自报附加字段不应进留档"
        a = gate_archive(extra_reports=[claimed])
        self.assertNotIn("自报附加字段",
                         a["submitted_reports"][0]["note"])


if __name__ == "__main__":
    unittest.main()
