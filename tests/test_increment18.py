"""增量 18 stated case：学习器/选择机制诊断后的转向。

覆盖键对齐学习格、覆盖权重降权且 Pareto 生效、绝对尺度
前沿偏好、后验混合先验拆分、池化结构候选、沙盒 push-only、
触发阈值/冷却修正。证据与扫描记账见
docs/pilot-2026-12-24c.md。
"""
import unittest
from collections import Counter

from tanjie.modules import (CoverageTracker, IntrinsicMotivation,
                            StructuralCausalModel, StructuralPlasticity)
from tanjie.types import (Action, AttributionDiagnosis,
                          InterventionProposal, PredictionDistribution)


def _proposal(obj_id=0, info=0.3, novelty=0.5, cost=3.0):
    return InterventionProposal(
        target_variable=f"position[obj{obj_id}]",
        action=Action("push", obj_id, (1, 0)),
        predicted_distribution=PredictionDistribution(
            variable=f"displacement[obj{obj_id}]",
            displacement_dist={"0": 0.5, "1": 0.5}),
        expected_cost=cost, expected_information_gain=info,
        expected_coverage_novelty=novelty)


def _homeo(margin=0.95):
    return {"h": {"energy_ratio": 1.0, "prediction_stability": 0.5},
            "h_star": {"energy_ratio": 0.5, "prediction_stability": 0.8},
            "h_min": {"energy_ratio": 0.05},
            "margin": margin, "survival_mode": False}


class TestCoverageKeyAlignment(unittest.TestCase):
    def test_key_ignores_direction_and_mass(self):
        base = CoverageTracker.coverage_key(1, 2, 1, Action("push", 0, (1, 0)))
        self.assertEqual(base, CoverageTracker.coverage_key(
            1, 2, 3, Action("push", 0, (0, -1))))
        self.assertNotEqual(base, CoverageTracker.coverage_key(
            1, 2, 1, Action("toggle", 0)))
        self.assertNotEqual(base, CoverageTracker.coverage_key(
            0, 2, 1, Action("push", 0, (1, 0))))


class TestCoverageWeightEffectiveInPareto(unittest.TestCase):
    def test_weight_changes_front_preference(self):
        # 同信息、覆盖不同、代价差 1（保两者同在前沿）：
        # 偏好差 = w*0.9 - w_cost*1，w 足够大时选高新颖
        # 增量 20 后代价恒计价（旧式 a=1 时 (1-a) 把代价
        # 关掉，偏好差只剩 w*0.9，属旧定义偶然）
        covered = _proposal(0, info=0.3, novelty=0.1, cost=2.0)
        novel = _proposal(1, info=0.3, novelty=1.0, cost=3.0)
        for w, gap, winner in ((0.0, -0.01, covered),
                               (0.01, -0.001, covered),
                               (0.1, 0.08, novel)):
            decision = IntrinsicMotivation(w_coverage=w).select(
                [covered, novel], _homeo())
            prefs = [e["front_preference"] for e in decision.ledger]
            self.assertAlmostEqual(prefs[1] - prefs[0], gap, places=9)
            self.assertIs(decision.proposal, winner)

    def test_default_weight_downweighted(self):
        self.assertEqual(IntrinsicMotivation.W_COVERAGE, 0.01)


class TestPosteriorPriorSplit(unittest.TestCase):
    def test_mixture_sharper_than_double_prior(self):
        # 软计数各 5 次确定性结果：先验拆分后混合分布应比
        # 双份先验口径更锐（p_true 更高）
        counts = Counter({"2": 5})
        split = StructuralCausalModel.dist_from_counts(
            counts, prior_total=StructuralCausalModel.PRIOR_TOTAL / 2)
        double = StructuralCausalModel.dist_from_counts(counts)
        self.assertGreater(split["2"], double["2"])


class TestPooledStructuralCandidate(unittest.TestCase):
    def _diagnosis(self):
        return AttributionDiagnosis(
            residual_id="r18", candidate_causes={"missing_variable": 1.0},
            conclusion="missing_variable", timestamp=100)

    def test_pooled_commits_when_color_determines_displacement(self):
        # 位移由 color 决定、格样本稀疏：邻居池化应改善留出
        events = []
        for color, outcome in ((0, "1"), (1, "2")):
            for shape in range(3):
                events += [{"color": color, "shape": shape, "mass": 1,
                            "outcome": outcome,
                            "action": {"type": "push"},
                            "evidence_source": "intervention"}] * 10
        scm = StructuralCausalModel()
        for e in events:
            scm.update_from_transition(e["color"], e["shape"],
                                       int(e["outcome"]), False,
                                       mass=e["mass"])
        proposal = StructuralPlasticity().propose_and_validate(
            scm, self._diagnosis(), events)
        result = proposal.sandbox_validation_result
        self.assertTrue(result["passed"], result)
        self.assertEqual(result["candidate_node"],
                         StructuralCausalModel.POOLED_NODE)
        self.assertIn(StructuralCausalModel.CONDITIONAL_NODE,
                      result["candidate_improvements"])
        plasticity = StructuralPlasticity()
        self.assertTrue(plasticity.commit(scm, proposal))
        self.assertIn(StructuralCausalModel.POOLED_NODE, scm.active_nodes)
        # 池化先验进入预测：未采样格借同色邻居偏向 2 格
        dist = scm.predict_displacement(1, 0, mass=1)
        self.assertGreater(dist["2"], dist["1"])

    def test_sandbox_excludes_toggle_events(self):
        events = ([{"color": 0, "shape": 0, "mass": 1, "outcome": "1",
                    "action": {"type": "push"},
                    "evidence_source": "intervention"}] * 30
                  + [{"color": 0, "shape": 0, "mass": 1, "outcome": "0",
                      "action": {"type": "toggle"},
                      "evidence_source": "intervention"}] * 30)
        train, holdout = StructuralPlasticity._split_events(events)
        self.assertEqual(len(train) + len(holdout), 30)
        self.assertTrue(all(e["outcome"] == "1"
                            for e in train + holdout))


class TestTriggerEvidence(unittest.TestCase):
    def test_threshold_reachable_and_cooldown_by_residuals(self):
        scm = StructuralCausalModel()
        plasticity = StructuralPlasticity()
        # 增量 45：触发只认 intervention 来源残差，显式登记
        for _ in range(5):
            scm.record_residual(0.9, "intervention")
        self.assertIsNotNone(plasticity.diagnose(scm, step=10))
        # 尝试后冷却按残差条数：步号重置（新回合）不误 block，
        # 残差未新增 20 条仍冷却
        plasticity._last_attempt_residual_n = len(
            scm.intervention_residuals())
        self.assertIsNone(plasticity.diagnose(scm, step=0))
        for _ in range(20):
            scm.record_residual(0.9, "intervention")
        self.assertIsNotNone(plasticity.diagnose(scm, step=0))
        # 典型残差水平（试点均值约 0.49）不触发
        scm.residual_history = []
        scm.residual_sources = []
        for _ in range(30):
            scm.record_residual(0.49, "intervention")
        plasticity._last_attempt_residual_n = None
        self.assertIsNone(plasticity.diagnose(scm, step=50))


if __name__ == "__main__":
    unittest.main()
