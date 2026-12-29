"""增量 47 stated case：转向归档最终口径三处同步、不记已证伪。"""
import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent


def read(rel):
    return (ROOT / rel).read_text(encoding="utf-8")


class TestIncrement47(unittest.TestCase):
    def test_readme_final_status_wording(self):
        readme = read("README.md")
        for phrase in ("转向归档，不跑正式判定", "核心假设未证实",
                       "预判定无方向", "正式未跑", "不记已证伪",
                       "O3 部分关闭", "S10 降级绕过", "R8 未关闭",
                       "方法论资产清单"):
            self.assertIn(phrase, readme)

    def test_no_falsified_claim(self):
        for rel in ("README.md", "docs/bounded-continuation-plan.md",
                    "docs/strategy-and-testing.md"):
            text = read(rel)
            self.assertNotIn("核心假设已证伪", text)
            self.assertNotIn("框架已证伪", text)

    def test_bounded_plan_pivot_record(self):
        plan = read("docs/bounded-continuation-plan.md")
        self.assertIn("转向定夺记录（增量 47", plan)
        self.assertIn("有界段在增量 47 提前", plan)
        self.assertIn("停每日增量", plan)

    def test_strategy_section_22(self):
        strategy = read("docs/strategy-and-testing.md")
        self.assertIn("## 22. 增量 47 判断", strategy)
        self.assertIn("不记已证伪", strategy)


if __name__ == "__main__":
    unittest.main()
