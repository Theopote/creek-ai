"""增量 36 stated case：v1.4 附录哈希登记 + 正式种子冻结登记。

钉住：清单含附录冻结哈希、正式种子 12 个由附录哈希确定性派生
且与试点种子不相交、核验双向查缺（旧清单缺登记点名）、换种子
点名、重写清单不抹掉已登记封存哈希、门禁校验两项 satisfied
而封存项仍 blocked（正式仿真仍不开跑）。
"""
import json
import pathlib
import shutil
import tempfile
import unittest

import check_gate4
import decision

ROOT = pathlib.Path(__file__).resolve().parent.parent
EXPECTED_SEEDS = [120547, 661104, 534029, 606517, 538491, 360160,
                  561678, 378328, 240521, 297215, 242191, 652747]


class TestIncrement36ManifestAndSeeds(unittest.TestCase):
    def test_manifest_registers_appendix_and_formal_seeds(self):
        manifest = json.loads(
            (ROOT / "freeze-manifest.json").read_text(encoding="utf-8"))
        entry = manifest["files"]["protocol_v1_4_appendix"]
        self.assertEqual(entry["path"],
                         "docs/protocol-v1.4-appendix-draft.md")
        self.assertEqual(entry["sha256"], decision.APPENDIX_FROZEN_SHA256)
        self.assertEqual(manifest["appendix_version"],
                         "tanjie-protocol-v1.4-appendix")
        formal = manifest["formal_seeds"]
        self.assertEqual(formal["seeds"], EXPECTED_SEEDS)
        self.assertEqual(formal["count"], 12)
        self.assertEqual(formal["frozen_increment"], 36)
        self.assertIsNone(manifest["sealed_combo_hash"])
        self.assertEqual(decision.verify_freeze_manifest(), [])

    def test_formal_seeds_derivation_deterministic_disjoint(self):
        self.assertEqual(decision.derive_formal_seeds(), EXPECTED_SEEDS)
        self.assertEqual(decision.derive_formal_seeds(),
                         decision.derive_formal_seeds())
        self.assertEqual(len(set(EXPECTED_SEEDS)), 12)
        self.assertFalse(set(EXPECTED_SEEDS)
                         & set(decision.PILOT_SEEDS_EXCLUDED))
        self.assertTrue({0, 1, 2, 3, *range(101, 109)}
                        <= set(decision.PILOT_SEEDS_EXCLUDED))
        # 附录哈希变则种子集变：种子绑冻结文本，不能事后挑。
        self.assertNotEqual(
            decision.derive_formal_seeds("0" * 64), EXPECTED_SEEDS)

    def _copy_tree(self, td):
        root = pathlib.Path(td)
        manifest = decision.build_freeze_manifest()
        for entry in manifest["files"].values():
            p = root / entry["path"]
            p.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / entry["path"], p)
        return root, manifest

    def test_verify_names_missing_registration_and_seed_swap(self):
        with tempfile.TemporaryDirectory() as td:
            root, manifest = self._copy_tree(td)
            # 旧式清单：删附录登记与正式种子，核验必须点名而非放过。
            old = json.loads(json.dumps(manifest))
            del old["files"]["protocol_v1_4_appendix"]
            del old["formal_seeds"]
            del old["appendix_version"]
            (root / "freeze-manifest.json").write_text(
                json.dumps(old), encoding="utf-8")
            problems = decision.verify_freeze_manifest(root)
            self.assertTrue(any("protocol_v1_4_appendix" in p
                                and "缺登记" in p for p in problems))
            self.assertTrue(any("formal_seeds" in p for p in problems))
            # 换一个种子同样点名。
            swapped = json.loads(json.dumps(manifest))
            swapped["formal_seeds"]["seeds"][0] = 999999
            (root / "freeze-manifest.json").write_text(
                json.dumps(swapped), encoding="utf-8")
            problems = decision.verify_freeze_manifest(root)
            self.assertTrue(any("formal_seeds" in p for p in problems))

    def test_rewrite_preserves_registered_sealed_hash(self):
        with tempfile.TemporaryDirectory() as td:
            root, manifest = self._copy_tree(td)
            manifest["sealed_combo_hash"] = "a" * 64
            (root / "freeze-manifest.json").write_text(
                json.dumps(manifest), encoding="utf-8")
            rebuilt = decision.build_freeze_manifest(root)
            self.assertEqual(rebuilt["sealed_combo_hash"], "a" * 64)

    def test_gate_check_items(self):
        items = {i["item"]: i for i in check_gate4.collect()}
        self.assertEqual(
            items["protocol_v1.4_appendix_in_manifest"]["status"],
            "satisfied")
        self.assertEqual(
            items["formal_seeds_frozen_registered"]["status"],
            "satisfied")
        # 唯一剩余前置仍 blocked：正式仿真不开跑。
        self.assertEqual(items["sealed_combo_hash_registered"]["status"],
                         "blocked")

    def test_docs_record_increment36(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("增量 36", readme)
        self.assertIn("120547", readme)
        pkg = (ROOT / "docs/v1.4-approval-package.md").read_text(
            encoding="utf-8")
        self.assertIn("增量 36 已完成", pkg)
        self.assertIn("唯一剩余", pkg)


if __name__ == "__main__":
    unittest.main()
