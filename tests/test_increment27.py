"""增量 27：观察关专项核对（S10）+ ECE 池化/噪声地板 + v1.3 冻结口径。

诊断结论（docs/pilot-2026-12-24k.md）：
- 观察关世界静止、探针真值不回流，未预训练系统陈述恒空、
  探针恒先验，C 与 A 逐项相同——S10 是结构性零信息，
  不是陈述生成器没接通；先验陈述可刷 F1 但不算观察学习，
  不采纳。修复须协议修订（被动动力学）或结论降级标注。
- 逐回合 ECE（n=40、每箱 4 条）完美校准噪声地板约 0.17，
  0.158 徘徊主要是估计量小样本上偏；池化口径并列报告，
  正式判定口径待 v1.4 附录冻结写明。
- 协议 v1.3 经 WL 本人 2026-12-24 批准冻结（608 行
  6b0e205b…），取代 v1.2；冻结文本一字未改。
"""
import hashlib
import json
import pathlib
import unittest

from tanjie import metrics
from tanjie.runner import derive_seed, run_episode, run_experiment
from tanjie.systems import build_agent

ROOT = pathlib.Path(__file__).resolve().parent.parent


class TestEceNoiseFloor(unittest.TestCase):
    def test_floor_at_episode_n_is_near_falsification_line(self):
        confs = [0.55 + 0.4 * i / 39 for i in range(40)]
        floor = metrics.ece_noise_floor(confs, sims=400, seed=0)
        # 完美校准、n=40：地板与 0.15 证伪线同量级
        self.assertGreater(floor, 0.10)
        self.assertLess(floor, 0.25)

    def test_floor_shrinks_when_pooled(self):
        confs40 = [0.55 + 0.4 * i / 39 for i in range(40)]
        floor40 = metrics.ece_noise_floor(confs40, sims=200, seed=0)
        floor600 = metrics.ece_noise_floor(confs40 * 15, sims=200, seed=0)
        self.assertLess(floor600, floor40 / 2)

    def test_floor_empty_is_nan_and_deterministic(self):
        self.assertNotEqual(metrics.ece_noise_floor([]),
                            metrics.ece_noise_floor([]))
        confs = [0.8] * 40
        self.assertEqual(metrics.ece_noise_floor(confs, sims=50, seed=1),
                         metrics.ece_noise_floor(confs, sims=50, seed=1))


class TestPooledEceArchiving(unittest.TestCase):
    def test_summary_has_pooled_ece_and_floor(self):
        result = run_experiment("C", master_seed=0, episodes_per_stage=2,
                                max_steps=60)
        entry = result["summary"]["intervene"]
        self.assertIn("ece_calibrated_pooled", entry)
        self.assertIn("ece_noise_floor_calibrated", entry)
        self.assertGreater(entry["ece_pooled_n"], 0)
        # 池化 n = 各回合 confidence_pairs 总数
        total = sum(len(e["confidence_pairs"])
                    for e in result["stage_results"]["intervene"])
        self.assertEqual(entry["ece_pooled_n"], total)
        self.assertEqual(result["protocol_version"],
                         "tanjie-minimal-experiment-protocol-v1.3")


class TestObserveStageS10(unittest.TestCase):
    def test_unpretrained_observe_is_zero_information(self):
        # C 与 A 观察关逐项相同：陈述恒空、探针恒先验、计数恒零
        results = {}
        for system in ("A", "C"):
            agent = build_agent(system, seed=derive_seed(0, system, "agent"))
            ep = run_episode(agent, "observe",
                             derive_seed(0, "env", "observe", 0),
                             max_steps=50)
            results[system] = ep
            self.assertEqual(ep["rule_statement"], {})
            self.assertEqual(ep["rule_statement_score"]["f1"], 0.0)
            self.assertEqual(
                sum(sum(c.values())
                    for c in agent.scm.displacement_counts.values()), 0)
        self.assertEqual(results["A"]["probe_brier"],
                         results["C"]["probe_brier"])

    def test_observe_summary_fields(self):
        result = run_experiment("C", master_seed=0, episodes_per_stage=2,
                                max_steps=30)
        entry = result["summary"]["observe"]
        self.assertEqual(entry["rule_statement_f1_median"], 0.0)
        self.assertEqual(entry["rule_statement_nonempty_rate"], 0.0)
        self.assertGreater(entry["probe_count_total"], 0)


class TestProtocolV13Frozen(unittest.TestCase):
    def test_v13_file_hash_is_approved_freeze(self):
        data = (ROOT / "docs/protocol-v1.3-draft.md").read_bytes()
        self.assertEqual(
            hashlib.sha256(data).hexdigest(),
            "6b0e205bcc175bedbf7117fc731ed3441d156157d6767fcbae966cbf6"
            "ed7565b")
        self.assertEqual(data.decode("utf-8").count("\n"), 608)

    def test_manifest_points_at_v13(self):
        manifest = json.loads(
            (ROOT / "freeze-manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["protocol_version"],
                         "tanjie-minimal-experiment-protocol-v1.3")
        self.assertEqual(manifest["files"]["protocol"]["path"],
                         "docs/protocol-v1.3-draft.md")
        self.assertTrue(
            manifest["files"]["protocol"]["sha256"].startswith("6b0e205b"))

    def test_gate4_check_v13_satisfied(self):
        import check_gate4
        items = {i["item"]: i for i in check_gate4.collect()}
        self.assertEqual(items["protocol_v1.3_frozen"]["status"],
                         "satisfied")
        # v1.4 附录增量 35 已冻结 satisfied；封存哈希仍未登记
        self.assertEqual(
            items["protocol_v1.4_appendix_frozen"]["status"], "satisfied")
        self.assertEqual(
            items["sealed_combo_hash_registered"]["status"], "blocked")


if __name__ == "__main__":
    unittest.main()
