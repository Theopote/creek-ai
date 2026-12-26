"""增量 37：门 5 前置机检补真——正式种子派生重算、调参账互核。

此前 check_gate4 注释声称正式种子「与 derive_formal_seeds 逐项
核对」但代码只查个数/不相交，换一组同个数种子也能过；调参账
钉 pilot j 的 23/50，增量 33 已记 24/50 仍报旧账 satisfied。
本增量两处改真校验，stated case 钉住：篡改种子必 blocked、
现行账 24/50、门 5 唯一 blocked 为 R8 保管方且不放行。
"""
import copy
import json
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import check_gate4  # noqa: E402


def _item(items, name):
    return next(i for i in items if i["item"] == name)


class TestIncrement37(unittest.TestCase):
    def test_real_manifest_sole_blocker_is_sealed(self):
        items = check_gate4.collect()
        blocked = [i["item"] for i in items if i["status"] == "blocked"]
        self.assertEqual(blocked, ["sealed_combo_hash_registered"])

    def test_tampered_formal_seed_blocked(self):
        manifest = json.loads(
            (ROOT / "freeze-manifest.json").read_text(encoding="utf-8"))
        tampered = copy.deepcopy(manifest)
        tampered["formal_seeds"]["seeds"][0] += 1  # 同个数、仍不相交
        item = _item(check_gate4.collect(tampered),
                     "formal_seeds_frozen_registered")
        self.assertEqual(item["status"], "blocked")
        self.assertIn("派生不一致", item["evidence"])

    def test_tampered_appendix_hash_blocked(self):
        manifest = json.loads(
            (ROOT / "freeze-manifest.json").read_text(encoding="utf-8"))
        tampered = copy.deepcopy(manifest)
        tampered["formal_seeds"]["appendix_sha256"] = "0" * 64
        item = _item(check_gate4.collect(tampered),
                     "formal_seeds_frozen_registered")
        self.assertEqual(item["status"], "blocked")

    def test_tuning_account_current_24_of_50(self):
        self.assertEqual((check_gate4.TUNING_USED,
                          check_gate4.TUNING_BUDGET), (24, 50))
        item = _item(check_gate4.collect(), "tuning_budget_accounted")
        self.assertEqual(item["status"], "satisfied")
        self.assertIn("24/50", item["evidence"])
        self.assertNotIn("23/50", item["evidence"])


if __name__ == "__main__":
    unittest.main()
