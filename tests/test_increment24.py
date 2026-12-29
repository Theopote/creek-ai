"""增量 24：结构候选形态筛选——隐藏后验条件节点 + 交互边节点。

筛选判据：触发后预测改变率（沙盒同划分、候选分布 vs 边际基线
逐条 TV>1e-9 占比），零者淘汰不进消融。试点轨迹筛选两形态
均非零存活（docs/pilot-2026-12-24i.md §1），本文件钉住：
改变率零/非零 stated case、影子计数与预测时点边际防泄漏、
沙盒候选集与单形态消融排除、节点激活进活预测路径且优先于
软计数混合、提交种子计数。边际 0.02 不放宽。
"""
import dataclasses
import unittest
from collections import Counter

from tanjie.agent import SystemConfig, TanjieAgent
from tanjie.modules import StructuralCausalModel, StructuralPlasticity
from tanjie.systems import SYSTEMS
from tanjie.types import AttributionDiagnosis


def _diagnosis():
    return AttributionDiagnosis(
        residual_id="r", candidate_causes={"missing_variable": 1.0},
        conclusion="missing_variable", timestamp=0)


def _events(feature, n=60):
    """outcome 由 feature 二分决定：0->位移1，1->位移2。"""
    events = []
    for i in range(n):
        v = i % 2
        e = {"color": 0, "shape": 0, "mass": 1,
             "outcome": "2" if v else "1",
             "action": {"type": "push"},
             "evidence_source": "intervention"}
        e[feature] = v
        events.append(e)
    return events


class TestPredictionChangeRate(unittest.TestCase):
    def test_zero_change_when_feature_constant(self):
        events = _events("hidden_bin")
        for e in events:
            e["hidden_bin"] = 0
            e["outcome"] = "1"
        train, holdout = StructuralPlasticity._split_events(events)
        rate = StructuralPlasticity.prediction_change_rate(
            train, holdout, "hidden_conditional")
        self.assertEqual(rate["changed_rate"], 0.0)
        self.assertEqual(rate["mean_tv"], 0.0)

    def test_nonzero_change_when_feature_splits_outcome(self):
        train, holdout = StructuralPlasticity._split_events(
            _events("hidden_bin"))
        rate = StructuralPlasticity.prediction_change_rate(
            train, holdout, "hidden_conditional")
        self.assertGreater(rate["changed_rate"], 0.9)
        self.assertGreater(rate["mean_tv"], 0.1)
        # 交互边增量 25 非对称接管：无邻居半数退化边际不改变，
        # 改变率约半数——仍非零存活，但口径与活路径一致
        train, holdout = StructuralPlasticity._split_events(
            _events("neighbor_present"))
        rate = StructuralPlasticity.prediction_change_rate(
            train, holdout, "interaction_edge")
        self.assertGreater(rate["changed_rate"], 0.4)
        self.assertLess(rate["changed_rate"], 0.6)
        self.assertGreater(rate["mean_tv"], 0.1)

    def test_missing_feature_counts_as_no_change(self):
        events = _events("hidden_bin")
        for e in events:
            del e["hidden_bin"]
        train, holdout = StructuralPlasticity._split_events(events)
        rate = StructuralPlasticity.prediction_change_rate(
            train, holdout, "hidden_conditional")
        self.assertEqual(rate["changed_rate"], 0.0)
        self.assertEqual(rate["n"], len(holdout))


class TestShadowCountsAndLeakage(unittest.TestCase):
    def test_shadow_counts_and_pre_update_bin(self):
        scm = StructuralCausalModel()
        scm.register_hidden_objects([7])
        # 结果位移 2 会把后验推向 h=1，但分格须用更新前边际
        # （初始 0.5 -> bin 1 约定），不得偷看结果改格
        scm.update_from_transition(
            0, 0, displacement=2, linked=False, mass=1, obj_id=7,
            neighbor_present=True)
        self.assertEqual(scm.last_hidden_marginal_p1_pre, 0.5)
        self.assertEqual(scm.last_hidden_bin_pre, 1)
        self.assertEqual(scm.hidden_bin_counts[(0, 0, 1)]["2"], 1)
        self.assertEqual(scm.interaction_counts[(0, 0, 1)]["2"], 1)
        # 边际扫描记账延续：影子特征不是免费的
        self.assertGreater(scm.compute_energy, 0.0)


class TestSandboxCandidates(unittest.TestCase):
    def test_hidden_candidate_passes_and_commits(self):
        scm = StructuralCausalModel()
        plasticity = StructuralPlasticity(enabled=True)
        prop = plasticity.propose_and_validate(
            scm, _diagnosis(), _events("hidden_bin"))
        result = prop.sandbox_validation_result
        self.assertIn(StructuralCausalModel.HIDDEN_CONDITIONAL_NODE,
                      result["candidate_improvements"])
        self.assertGreater(
            result["candidate_prediction_change_rates"][
                StructuralCausalModel.HIDDEN_CONDITIONAL_NODE]
            ["changed_rate"], 0.9)
        self.assertEqual(result["improvement_margin"], 0.02)
        self.assertTrue(result["passed"])
        self.assertEqual(prop.diff["add_nodes"],
                         [StructuralCausalModel.HIDDEN_CONDITIONAL_NODE])
        self.assertTrue(plasticity.commit(scm, prop))
        self.assertIn(StructuralCausalModel.HIDDEN_CONDITIONAL_NODE,
                      scm.active_nodes)
        self.assertGreater(
            sum(scm.hidden_bin_counts[(0, 0, 1)].values()), 0)

    def test_interaction_candidate_passes_and_commits(self):
        scm = StructuralCausalModel()
        plasticity = StructuralPlasticity(enabled=True)
        prop = plasticity.propose_and_validate(
            scm, _diagnosis(), _events("neighbor_present"))
        self.assertTrue(prop.sandbox_validation_result["passed"])
        self.assertEqual(prop.diff["add_nodes"],
                         [StructuralCausalModel.INTERACTION_EDGE_NODE])
        self.assertTrue(plasticity.commit(scm, prop))
        self.assertGreater(
            sum(scm.interaction_counts[(0, 0, 0)].values()), 0)

    def test_ablation_excludes_single_form(self):
        allowed = {n for n, _ in StructuralPlasticity.CANDIDATE_FORMS}
        allowed.discard(StructuralCausalModel.HIDDEN_CONDITIONAL_NODE)
        plasticity = StructuralPlasticity(
            enabled=True, allowed_candidates=allowed)
        prop = plasticity.propose_and_validate(
            StructuralCausalModel(), _diagnosis(), _events("hidden_bin"))
        self.assertNotIn(
            StructuralCausalModel.HIDDEN_CONDITIONAL_NODE,
            prop.sandbox_validation_result["candidate_improvements"])

    def test_config_ablation_wiring(self):
        cfg = dataclasses.replace(
            SYSTEMS["C"], interaction_edge_candidate=False)
        agent = TanjieAgent(cfg, seed=0)
        self.assertNotIn(StructuralCausalModel.INTERACTION_EDGE_NODE,
                         agent.plasticity.allowed_candidates)
        self.assertIn(StructuralCausalModel.HIDDEN_CONDITIONAL_NODE,
                      agent.plasticity.allowed_candidates)


class TestLivePredictionPath(unittest.TestCase):
    def test_interaction_node_overrides_soft_mixture(self):
        scm = StructuralCausalModel()
        # 软计数充足时旧路径走后验混合；交互节点接管后须改走
        # 交互分格计数，否则提交不改变活预测
        for h in (0, 1):
            scm.hidden_displacement_counts[(0, 0, 1, h)] = Counter(
                {"1": 10.0})
        scm.interaction_counts[(0, 0, 1)] = Counter({"2": 10})
        scm.interaction_counts[(0, 0, 0)] = Counter({"0": 10})
        scm.active_nodes.add(StructuralCausalModel.INTERACTION_EDGE_NODE)
        dist_nb = scm.predict_displacement(
            0, 0, mass=1, obj_id=3, neighbor_present=True)
        dist_iso = scm.predict_displacement(
            0, 0, mass=1, obj_id=3, neighbor_present=False)
        self.assertEqual(max(dist_nb, key=dist_nb.get), "2")
        # 增量 25 非对称接管：无邻居不接管，回退软混合（众数 1），
        # 不再走 (0,0,0) 碎片化分格（众数 0）
        self.assertEqual(max(dist_iso, key=dist_iso.get), "1")

    def test_hidden_bin_node_enters_prediction(self):
        scm = StructuralCausalModel()
        scm.register_hidden_objects([5])
        for _ in range(6):  # 锚点证据：位移恒 2 -> 边际偏向 h=1
            scm.update_hidden_posterior(5, 0, displacement=2)
        self.assertGreater(scm.hidden_marginal(5)[1], 0.5)
        scm.hidden_bin_counts[(0, 0, 1)] = Counter({"2": 10})
        scm.hidden_bin_counts[(0, 0, 0)] = Counter({"1": 10})
        scm.active_nodes.add(
            StructuralCausalModel.HIDDEN_CONDITIONAL_NODE)
        dist = scm.predict_displacement(0, 0, mass=1, obj_id=5)
        self.assertEqual(max(dist, key=dist.get), "2")

    def test_inactive_nodes_do_not_change_prediction(self):
        scm = StructuralCausalModel()
        scm.interaction_counts[(0, 0, 1)] = Counter({"2": 10})
        scm.hidden_bin_counts[(0, 0, 1)] = Counter({"2": 10})
        dist = scm.predict_displacement(
            0, 0, mass=1, obj_id=3, neighbor_present=True)
        self.assertEqual(max(dist, key=dist.get), "1")  # 先验口径


if __name__ == "__main__":
    unittest.main()
