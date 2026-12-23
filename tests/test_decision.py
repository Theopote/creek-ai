"""判定脚本测试（协议第 7 节 + BF01 冲突矩阵 + 冻结清单）。"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import decision  # noqa: E402


def make_run(system, seed, brier, ece=0.05, energy=500.0, exploration=None):
    stages = {}
    for st in ("observe", "intervene", "transfer", "shift"):
        eps = []
        for i in range(10):
            ep = {"brier": brier + 0.001 * ((seed + i) % 3 - 1),
                  "ece": ece, "energy_used": energy,
                  "shift_exposed": True}
            if exploration is not None:
                ep["exploration_efficiency"] = exploration
            eps.append(ep)
        stages[st] = eps
    return {"system": system, "master_seed": seed, "stage_results": stages}


def archives(c_brier, base_brier, exploration=0.5, c_ece=0.05):
    out = {}
    for system, b in (("C", c_brier), ("B-vis", base_brier),
                      ("G", base_brier + 0.05), ("D", base_brier),
                      ("E", base_brier), ("F", base_brier)):
        out[system] = {s: make_run(system, s, b, ece=c_ece if system == "C"
                                   else 0.08,
                                   energy=400.0 if system == "C" else 600.0,
                                   exploration=exploration if system == "C"
                                   else (0.2 if exploration is not None
                                         else None))
                       for s in range(12)}
    return out


class TestDecision(unittest.TestCase):
    def test_clear_win_established(self):
        v = decision.decide(archives(0.10, 0.30))
        self.assertEqual(v["labels"]["intervention_prediction"], "clear_win")
        self.assertEqual(v["labels"]["transfer"], "clear_win")
        self.assertTrue(v["framework_established"])
        self.assertFalse(v["falsification"]["falsified"])
        self.assertEqual(v["conclusion"], "established")
        self.assertTrue(v["ablations"]["F"]["contribution_established"])

    def test_equivalent_falsified_via_matrix(self):
        v = decision.decide(archives(0.200, 0.201))
        det = v["falsification"]["details"]["intervention_prediction"]
        self.assertTrue(det["tost_equivalent"])
        self.assertIn(det["joint_verdict"],
                      ("equivalent_confirmed", "equivalent_tost_only"))
        self.assertTrue(v["falsification"]["falsified"])
        self.assertEqual(v["conclusion"], "falsified")

    def test_missing_dimension_not_available(self):
        v = decision.decide(archives(0.10, 0.30, exploration=None))
        self.assertEqual(v["dimensions"]["exploration_efficiency"]["status"],
                         "not_available")
        self.assertEqual(v["labels"]["exploration_efficiency"],
                         "not_available")
        self.assertFalse(v["framework_established"])

    def test_ece_two_stages_falsifies(self):
        v = decision.decide(archives(0.10, 0.30, c_ece=0.20))
        self.assertTrue(v["falsification"]["ece_over_threshold_two_stages"])
        self.assertTrue(v["falsification"]["falsified"])

    def test_load_archives_and_cli(self):
        with tempfile.TemporaryDirectory() as td:
            for system, runs in archives(0.10, 0.30).items():
                for seed, run in runs.items():
                    (Path(td) / f"run-{system}-seed{seed}.json").write_text(
                        json.dumps(run), encoding="utf-8")
            out = Path(td) / "verdict.json"
            self.assertEqual(decision.main([td, "--out", str(out)]), 0)
            verdict = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(verdict["conclusion"], "established")
            with self.assertRaises(ValueError):
                decision.load_archives([Path(td) / "nope.json"])

    def test_freeze_manifest_roundtrip_and_tamper(self):
        manifest = decision.build_freeze_manifest()
        for name in ("protocol", "environment", "metrics",
                     "decision_script", "golden_manifest"):
            self.assertEqual(len(manifest["files"][name]["sha256"]), 64)
        self.assertIsNone(manifest["sealed_combo_hash"])
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for entry in manifest["files"].values():
                p = root / entry["path"]
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes((ROOT / entry["path"]).read_bytes())
            (root / "freeze-manifest.json").write_text(
                json.dumps(manifest), encoding="utf-8")
            self.assertEqual(decision.verify_freeze_manifest(root), [])
            (root / "decision.py").write_text("# tampered", encoding="utf-8")
            problems = decision.verify_freeze_manifest(root)
            self.assertTrue(any("decision_script" in p for p in problems))


if __name__ == "__main__":
    unittest.main()
