"""增量 26：门 4 前置清点校验脚本。"""
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import check_gate4  # noqa: E402


class TestGate4Check(unittest.TestCase):
    def test_collect_items_well_formed(self):
        items = check_gate4.collect()
        self.assertGreaterEqual(len(items), 8)
        for item in items:
            self.assertIn(item["status"], ("satisfied", "blocked"))
            self.assertTrue(item["evidence"])

    def test_manifest_and_costs_satisfied_after_recalc(self):
        by_name = {i["item"]: i["status"] for i in check_gate4.collect()}
        self.assertEqual(by_name["freeze_manifest_hashes"], "satisfied")
        self.assertEqual(
            by_name["compute_cost_hash_matches_manifest"], "satisfied")

    def test_blocked_items_are_the_known_ones(self):
        blocked = {i["item"] for i in check_gate4.collect()
                   if i["status"] == "blocked"}
        # 封存保管方 + v1.4 未冻结。增量 27 更新：v1.3 已于
        # 2026-12-24 经 WL 本人批准冻结，该项转 satisfied，
        # blocked 由 3 降为 2；若将来再关闭，此测试须同步更新
        self.assertEqual(blocked, {"sealed_combo_hash_registered",
                                   "protocol_v1.4_appendix_frozen"})

    def test_cli_json_and_strict_exit(self):
        out = subprocess.run([sys.executable, "check_gate4.py"],
                             cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(out.returncode, 0)
        payload = json.loads(out.stdout)
        self.assertFalse(payload["gate4_ready"])
        self.assertEqual(payload["blocked_count"], 2)
        strict = subprocess.run(
            [sys.executable, "check_gate4.py", "--strict"],
            cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(strict.returncode, 1)


if __name__ == "__main__":
    unittest.main()
