"""增量 41 stated case：有界继续计划判据钉住，防事后移动。"""
import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
PLAN = (ROOT / "docs" / "bounded-continuation-plan.md").read_text(encoding="utf-8")
STRATEGY = (ROOT / "docs" / "strategy-and-testing.md").read_text(encoding="utf-8")
README = (ROOT / "README.md").read_text(encoding="utf-8")


class BoundedContinuationPlanTest(unittest.TestCase):
    def test_deadline_hard_cap(self):
        self.assertIn("增量 41–55", PLAN)
        self.assertIn("不自动续期", PLAN)
        self.assertIn("sealed_combo_hash", PLAN)

    def test_stop_signals(self):
        self.assertIn("BF01 > 3", PLAN)
        self.assertIn("结构可塑贡献仍为零", PLAN)
        self.assertIn("do_claims_allowed 仍为空", PLAN)

    def test_continue_threshold_both_required(self):
        self.assertIn("d > −0.2", PLAN)
        self.assertIn("d ≥ 0.35", PLAN)
        self.assertIn("两条同时满足", PLAN)

    def test_pivot_and_do_first(self):
        self.assertIn("降级为方法论资产", PLAN)
        self.assertIn("do 声称能过门", PLAN)
        self.assertIn("held/position 真实送测", PLAN)

    def test_strategy_readme_synced(self):
        self.assertIn("## 16. 增量 41 判断", STRATEGY)
        self.assertIn("bounded-continuation-plan.md", STRATEGY)
        self.assertIn("bounded-continuation-plan.md", README)
        self.assertIn("死线增量 55", README)


if __name__ == "__main__":
    unittest.main()
