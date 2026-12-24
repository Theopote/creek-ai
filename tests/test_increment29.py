"""增量 29：门 4 扩大试点口径预写（docs/gate4-plan.md）机检。

只核对预写文本的关键口径是否写死，不运行门 4、不接触封存集。
"""
import pathlib
import unittest

PLAN = (pathlib.Path(__file__).resolve().parent.parent
        / "docs" / "gate4-plan.md").read_text(encoding="utf-8")


class TestGate4PlanPreregistered(unittest.TestCase):
    def test_not_run_and_internal_only(self):
        self.assertIn("门 4 未运行", PLAN)
        self.assertIn("内部验证", PLAN)
        self.assertIn("不自动进门 5", PLAN)

    def test_scale_and_seed_isolation(self):
        self.assertIn("{101, 102, 103, 104, 105, 106, 107, 108}", PLAN)
        self.assertIn("{0, 1, 2, 3}", PLAN)
        self.assertIn("20 回合", PLAN)
        self.assertIn("8960 回合", PLAN)
        self.assertIn("永不进正式集", PLAN)

    def test_arms_written_down(self):
        for arm in ("C-no-temperature", "C-no-calibration", "C-scalar",
                    "C-with-coverage", "C-no-hidden-conditional",
                    "C-no-interaction-edge", "B-oracle"):
            self.assertIn(arm, PLAN)

    def test_unproven_criteria_preregistered(self):
        self.assertIn("未证实口径（预写", PLAN)
        self.assertIn("结构可塑性整体", PLAN)
        self.assertIn("Pareto 默认关", PLAN)
        self.assertIn("不事后挑低者", PLAN)

    def test_stopping_rules(self):
        self.assertIn("不偷看", PLAN)
        self.assertIn("本轮作废", PLAN)
        self.assertIn("换新种子", PLAN)
        self.assertIn("调参累计保持 23/50", PLAN)

    def test_sealed_untouched(self):
        self.assertIn("封存集 / R8 全程不接触", PLAN)


if __name__ == "__main__":
    unittest.main()
