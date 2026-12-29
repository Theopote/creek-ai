"""增量 38 stated case：O3 干预一致性三子测试与当前变量审计。

合成记录只验证判定机制按设计运行，不构成任何变量在环境中
通过/不通过的实证结论（当前变量审计除外：无 do 接口是代码
结构事实）。阈值事前写死，未用数据拟合。
"""
import unittest

from tanjie.intervention_consistency import (
    FAIL, INSUFFICIENT, PASS, InterventionRecord,
    audit_current_scm_variables, evaluate)


def make_records(compliance_bad=0, outcome_by_context=None,
                 nd_by_value=None, n=16):
    """两 do 值 × 两 context 的平衡合成记录。"""
    recs = []
    bad_left = compliance_bad
    for value in (0, 1):
        for ctx in ("ctx_a", "ctx_b"):
            for i in range(n // 2):
                observed = value
                if bad_left > 0:
                    observed = 1 - value
                    bad_left -= 1
                outcome = (outcome_by_context or {}).get(
                    (value, ctx), i % 2)
                nd = (nd_by_value or {}).get(value, i % 2)
                recs.append(InterventionRecord(
                    target="x", do_value=value, observed_value=observed,
                    context=ctx, outcome=outcome,
                    non_descendants={"z": nd}))
    return recs


class TestO3Gate(unittest.TestCase):
    def test_clean_variable_passes_all_three(self):
        report = evaluate("x", make_records())
        self.assertEqual(report["verdict"], PASS)
        for sub in report["subtests"].values():
            self.assertEqual(sub["status"], PASS)
        self.assertNotIn("score", report)  # 不合成总分

    def test_unreliable_do_fails_manipulability(self):
        # 32 条中 4 条实测 != do 值，compliance 0.875 < 0.95
        report = evaluate("x", make_records(compliance_bad=4))
        self.assertEqual(report["verdict"], FAIL)
        self.assertEqual(
            report["subtests"]["manipulability"]["status"], FAIL)

    def test_context_drift_fails_invariance(self):
        # do=0 时结果在 ctx_a 恒 0、ctx_b 恒 1：映射随 context 漂移
        report = evaluate("x", make_records(
            outcome_by_context={(0, "ctx_a"): 0, (0, "ctx_b"): 1}))
        self.assertEqual(report["verdict"], FAIL)
        self.assertEqual(report["subtests"]["invariance"]["status"], FAIL)
        self.assertEqual(
            report["subtests"]["manipulability"]["status"], PASS)

    def test_fat_hand_fails_modularity(self):
        # 非后代 z 随 do 值完全翻转：胖手干预
        report = evaluate("x", make_records(nd_by_value={0: 0, 1: 1}))
        self.assertEqual(report["verdict"], FAIL)
        self.assertEqual(report["subtests"]["modularity"]["status"], FAIL)

    def test_insufficient_evidence_never_passes(self):
        few = make_records(n=4)  # 每 do 值仅 4 条 < min_per_value 8
        report = evaluate("x", few)
        self.assertEqual(report["verdict"], INSUFFICIENT)
        empty = evaluate("x", [])
        self.assertEqual(empty["verdict"], INSUFFICIENT)

    def test_undeclared_non_descendants_is_insufficient(self):
        recs = make_records()
        for r in recs:
            r.non_descendants = {}
        report = evaluate("x", recs)
        self.assertEqual(report["verdict"], INSUFFICIENT)
        self.assertEqual(report["subtests"]["modularity"]["status"],
                         INSUFFICIENT)

    def test_thresholds_reported_verbatim(self):
        report = evaluate("x", make_records())
        self.assertEqual(report["thresholds"]["min_per_value"], 8)
        self.assertEqual(report["thresholds"]["min_compliance"], 0.95)
        self.assertEqual(report["thresholds"]["max_tv_invariance"], 0.20)
        self.assertEqual(report["thresholds"]["max_tv_modularity"], 0.20)

    def test_current_scm_variables_have_no_do_interface(self):
        rows = {r["variable"]: r for r in audit_current_scm_variables()}
        for name in ("color", "shape", "hidden_posterior_bin"):
            self.assertEqual(rows[name]["verdict"], FAIL, name)
            self.assertIsNone(rows[name]["do_interface"], name)
        # held/位置有 do 接口但未送测：证据不足，不冒充通过。
        # mass 增量 43 获得 adjust_mass 接口，同理无报告不放行。
        for name in ("held", "position", "mass"):
            self.assertEqual(rows[name]["verdict"], INSUFFICIENT, name)
            self.assertIsNotNone(rows[name]["do_interface"], name)


if __name__ == "__main__":
    unittest.main()
