"""增量 25：seed0 新形态提交微负诊断定案——修交互边形态。

诊断（docs/pilot-2026-12-24j.md）：消融配对微负只出现在
seed0（seed1/2 新形态从未提交、逐字相同）；同轨迹反事实
（活分布 vs 摘除节点分布、同一批 push 结果）显示交互边
伤害系统性集中：迁移关为主、96% 来自 neighbor=False 分支
——无邻居是基线情形，对称分格让它被半数数据的碎片化
分格接管并跳过软混合，纯付代价。隐藏条件同轨迹净正
（变天关大正、迁移关小负），消融微负由单个回合轨迹分叉
驱动，属噪声。定案：交互边改非对称接管（仅有邻居接管，
沙盒同口径），两形态默认保持开启、只留单形态消融臂；
无新数值常数，调参预算不增。
"""
import unittest
from collections import Counter

from tanjie.modules import StructuralCausalModel, StructuralPlasticity
from tanjie.systems import SYSTEMS


def _scm_with_interaction():
    scm = StructuralCausalModel()
    for h in (0, 1):
        scm.hidden_displacement_counts[(0, 0, 1, h)] = Counter(
            {"1": 10.0})
    scm.displacement_counts[(0, 0)] = Counter({"1": 20})
    scm.interaction_counts[(0, 0, 1)] = Counter({"2": 10})
    scm.interaction_counts[(0, 0, 0)] = Counter({"0": 10})
    return scm


class TestAsymmetricInteractionTakeover(unittest.TestCase):
    def test_no_neighbor_falls_back_to_baseline_path(self):
        scm = _scm_with_interaction()
        baseline = scm.predict_displacement(
            0, 0, mass=1, obj_id=3, neighbor_present=False)
        scm.active_nodes.add(
            StructuralCausalModel.INTERACTION_EDGE_NODE)
        iso = scm.predict_displacement(
            0, 0, mass=1, obj_id=3, neighbor_present=False)
        # 无邻居：节点激活与否分布逐字相同（基线/软混合路径）
        self.assertEqual(iso, baseline)
        self.assertEqual(max(iso, key=iso.get), "1")

    def test_neighbor_present_still_takes_over(self):
        scm = _scm_with_interaction()
        scm.active_nodes.add(
            StructuralCausalModel.INTERACTION_EDGE_NODE)
        dist = scm.predict_displacement(
            0, 0, mass=1, obj_id=3, neighbor_present=True)
        self.assertEqual(max(dist, key=dist.get), "2")

    def test_neighbor_present_sparse_cell_falls_back(self):
        scm = _scm_with_interaction()
        scm.interaction_counts[(0, 0, 1)] = Counter({"2": 1})
        scm.active_nodes.add(
            StructuralCausalModel.INTERACTION_EDGE_NODE)
        dist = scm.predict_displacement(
            0, 0, mass=1, obj_id=3, neighbor_present=True)
        self.assertEqual(max(dist, key=dist.get), "1")


class TestSandboxMatchesLiveForm(unittest.TestCase):
    def _events(self, n=60):
        events = []
        for i in range(n):
            v = i % 2
            events.append({
                "color": 0, "shape": 0, "mass": 1,
                "outcome": "2" if v else "1",
                "neighbor_present": v,
                "action": {"type": "push"},
                "evidence_source": "intervention"})
        return events

    def test_sandbox_no_neighbor_is_marginal(self):
        train, holdout = StructuralPlasticity._split_events(
            self._events())
        cand = StructuralPlasticity._holdout_distributions(
            train, holdout, mode="interaction_edge")
        base = StructuralPlasticity._holdout_distributions(
            train, holdout, mode="marginal")
        for e, c, b in zip(holdout, cand, base):
            if not e["neighbor_present"]:
                self.assertEqual(c, b)
            else:
                self.assertNotEqual(c, b)

    def test_sandbox_sparse_neighbor_cell_is_marginal(self):
        train = [{"color": 0, "shape": 0, "mass": 1, "outcome": "1",
                  "neighbor_present": 0,
                  "action": {"type": "push"}}] * 10 + [
                 {"color": 0, "shape": 0, "mass": 1, "outcome": "2",
                  "neighbor_present": 1,
                  "action": {"type": "push"}}]
        holdout = [{"color": 0, "shape": 0, "mass": 1,
                    "outcome": "2", "neighbor_present": 1,
                    "action": {"type": "push"}}]
        cand = StructuralPlasticity._holdout_distributions(
            train, holdout, mode="interaction_edge")
        base = StructuralPlasticity._holdout_distributions(
            train, holdout, mode="marginal")
        self.assertEqual(cand, base)


class TestDecisionAccounting(unittest.TestCase):
    def test_both_forms_stay_default_on(self):
        # 定案记账：不默认关（隐藏同轨迹净正、交互已修形态），
        # 单形态消融开关保留继续取证
        self.assertTrue(SYSTEMS["C"].hidden_conditional_candidate)
        self.assertTrue(SYSTEMS["C"].interaction_edge_candidate)


if __name__ == "__main__":
    unittest.main()
