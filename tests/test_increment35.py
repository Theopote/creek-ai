"""增量 35 stated case：v1.4 附录定夺冻结记录一致性。

Navi 2026-12-25 新规：不需 WL 本人批准，Navi/Muse 定夺、
Mlin 仅审查。钉住：附录冻结状态与 H 节 11 项、附录哈希与
冻结记录/README 一致、R8 不因冻结关闭、strategy 门 5 口径。
"""
import hashlib
import pathlib
import re
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent


def read(rel):
    return (ROOT / rel).read_text(encoding="utf-8")


class TestIncrement35Freeze(unittest.TestCase):
    def test_appendix_frozen_with_h_section(self):
        app = read("docs/protocol-v1.4-appendix-draft.md")
        self.assertIn("已冻结生效（增量 35，2026-12-25）", app)
        self.assertIn("## H. 增量 35 定夺记录", app)
        for marker in ("枚举上限保留 12", "降级声明", "常数表 v3 整表冻结",
                       "ECE 判定口径确认", "(b) 降级标注 + (i) 只登记不提交",
                       "不因本冻结关闭", "H=200 与原始条数门禁联合确认"):
            self.assertIn(marker, app)

    def test_appendix_hash_matches_records(self):
        data = (ROOT / "docs/protocol-v1.4-appendix-draft.md").read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        pkg = read("docs/v1.4-approval-package.md")
        self.assertIn(digest, pkg)
        self.assertIn(digest[:8], read("README.md"))
        lines = data.decode("utf-8").count("\n")
        self.assertIn(f"{lines} 行", pkg)

    def test_r8_not_closed_by_freeze(self):
        pkg = read("docs/v1.4-approval-package.md")
        self.assertIn("已定夺冻结生效（增量 35", pkg)
        self.assertIn("sealed_combo_hash 仍 null", pkg)
        self.assertIn("正式仿真/考试仍不得开跑", pkg)

    def test_strategy_no_wl_gate(self):
        st = read("docs/strategy-and-testing.md")
        self.assertIn("不需 WL 确认", st)
        self.assertIn("超限先报 Navi 知会", st)
        self.assertNotIn("规模报 WL 并确认", st)
        self.assertNotIn("须 WL 确认规模", st)


if __name__ == "__main__":
    unittest.main()
