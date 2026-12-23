"""金标准集验收测试（Mlin 规格 §9：构成/运行/纪律/哈希）。"""
import hashlib
import json
import shutil
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from tanjie.golden import (GoldenManifestError, check_changelog_attribution,
                           golden_gate, load_expectations, load_scenarios,
                           run_golden, verify_manifest)

ROOT = Path(__file__).resolve().parent.parent / "golden"


class TestGoldenComposition(unittest.TestCase):
    def test_counts_and_groups(self):
        scenarios = load_scenarios(ROOT)
        self.assertEqual(len(scenarios), 70)
        self.assertEqual(Counter(s.group for s in scenarios),
                         {"A": 42, "B": 12, "C": 8, "D": 8})
        a_focus = Counter(s.evaluator_fields["rules_focus"][0]
                          for s in scenarios if s.group == "A")
        self.assertEqual(a_focus, {f"R{i}": 6 for i in range(1, 8)})
        for s in scenarios:
            self.assertTrue(s.raw["notes"])
            self.assertTrue(4 <= len(s.initial_layout) <= 8)
            if s.group == "C":
                self.assertEqual(s.rule_change["at_step"], 100)
        expectations = load_expectations(ROOT)
        kinds = Counter(a.kind for v in expectations.values() for a in v)
        total = sum(kinds.values())
        self.assertGreaterEqual(kinds["structure"] / total, 0.80)
        self.assertLessEqual(kinds["trajectory_hash"], 7)


class TestGoldenRun(unittest.TestCase):
    def test_full_run_gate(self):
        report = run_golden(ROOT)
        self.assertEqual(report.passed, 70, report.summary_text())
        self.assertTrue(golden_gate(report))
        self.assertEqual(report.nondeterministic, ())

    def test_partial_run_labeled(self):
        report = run_golden(ROOT, groups={"A"})
        self.assertTrue(report.partial)
        self.assertEqual(report.total, 42)
        self.assertFalse(golden_gate(report))

    def test_wrong_expectation_located(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "golden"
            shutil.copytree(ROOT, root)
            epath = root / "expectations" / "A-R1-01.expected.json"
            raw = json.loads(epath.read_text("utf-8"))
            raw["assertions"][0]["pos"] = [0, 0]
            epath.write_text(json.dumps(raw, ensure_ascii=False), "utf-8")
            self._refresh_manifest(root, epath)
            report = run_golden(root, groups={"A"})
            failed = [r for r in report.results if not r.passed]
            self.assertEqual(failed[0].scenario_id, "A-R1-01")
            self.assertEqual(failed[0].assertion_index, 0)

    def _refresh_manifest(self, root, changed_path):
        manifest = json.loads((root / "manifest.json").read_text("utf-8"))
        rel = str(changed_path.relative_to(root))
        digest = hashlib.sha256(changed_path.read_bytes()).hexdigest()
        manifest["files"][rel] = digest
        sid = changed_path.name.split(".")[0]
        manifest["expectation_hashes"][sid] = digest
        from tanjie.golden import _manifest_sha
        manifest["manifest_sha256"] = _manifest_sha(manifest)
        (root / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False), "utf-8")


class TestGoldenDiscipline(unittest.TestCase):
    def test_manifest_tamper_detected(self):
        verify_manifest(ROOT)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "golden"
            shutil.copytree(ROOT, root)
            spath = root / "scenarios" / "A-R1-01.json"
            spath.write_text(spath.read_text("utf-8") + " ", "utf-8")
            with self.assertRaises(GoldenManifestError):
                verify_manifest(root)

    def test_changelog_attribution_required(self):
        self.assertEqual(check_changelog_attribution(ROOT, "golden-v1"), [])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "golden"
            shutil.copytree(ROOT, root)
            epath = root / "expectations" / "A-R1-01.expected.json"
            raw = json.loads(epath.read_text("utf-8"))
            raw["assertions"][0]["pos"] = [4, 6]
            epath.write_text(json.dumps(raw, ensure_ascii=False), "utf-8")
            TestGoldenRun()._refresh_manifest(root, epath)
            self.assertEqual(
                check_changelog_attribution(root, "golden-v1"), ["A-R1-01"])

    def test_agent_modules_no_golden_reference(self):
        repo = ROOT.parent
        for name in ("agent.py", "modules.py"):
            text = (repo / "tanjie" / name).read_text("utf-8")
            # 不引用 golden 包/期望文件路径（既有 golden_records 字段名除外）
            self.assertNotIn("import golden", text, name)
            self.assertNotIn("from .golden", text, name)
            self.assertNotIn("expectations/", text, name)
            self.assertNotIn("scenarios/", text, name)


if __name__ == "__main__":
    unittest.main()
