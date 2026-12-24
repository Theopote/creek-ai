"""增量 19 stated case：覆盖默认关 + Pareto-标量分叉诊断。

覆盖连续两轮试点消融相反（pilot-2026-12-24b/c），默认翻转
为关、只留消融臂可开（关不等于删）；分叉诊断同状态复算两
模式选择。证据见 docs/pilot-2026-12-24d.md。
"""
import unittest

from tanjie.agent import SystemConfig, TanjieAgent
from tanjie.modules import (IntrinsicMotivation,
                            summarize_fork_diagnostics)
from tanjie.systems import SYSTEMS
from tanjie.types import (Action, InterventionProposal,
                          PredictionDistribution)


def _proposal(obj_id=0, info=0.3, novelty=0.0, cost=3.0,
              action_type="push"):
    return InterventionProposal(
        target_variable=f"position[obj{obj_id}]",
        action=Action(action_type, obj_id,
                      (1, 0) if action_type == "push" else None),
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


class TestCoverageDefaultOff(unittest.TestCase):
    def test_default_config_and_systems_coverage_off(self):
        self.assertFalse(SystemConfig(name="X").coverage_exploration)
        for name, cfg in SYSTEMS.items():
            self.assertFalse(cfg.coverage_exploration, name)
        agent = TanjieAgent(SYSTEMS["C"], seed=0)
        self.assertFalse(agent.coverage.enabled)
        self.assertEqual(agent.intrinsic.w_coverage, 0.0)

    def test_ablation_arm_can_still_open(self):
        # 关不等于删：显式开启后 tracker/权重通路完整保留
        cfg = SystemConfig(name="C-with-coverage",
                           coverage_exploration=True)
        agent = TanjieAgent(cfg, seed=0)
        self.assertTrue(agent.coverage.enabled)
        self.assertEqual(agent.intrinsic.w_coverage,
                         cfg.coverage_weight)
        self.assertGreater(cfg.coverage_weight, 0.0)


class TestForkDiagnostic(unittest.TestCase):
    def _diagnose(self, candidates, margin=0.95, **kw):
        intrinsic = IntrinsicMotivation(**kw)
        decision = intrinsic.select(candidates, _homeo(margin))
        return intrinsic, decision, intrinsic.fork_diagnostic(
            decision.ledger, margin, decision.exploration_amplitude)

    def test_agree_when_scalar_pick_on_front_and_preferred(self):
        cands = [_proposal(0, info=0.5, cost=2.0),
                 _proposal(1, info=0.1, cost=5.0)]
        _, decision, diag = self._diagnose(cands)
        self.assertTrue(diag["agree"])
        self.assertEqual(diag["cause"], "agree")
        self.assertEqual(diag["pareto_index"], decision.selected_index)
        self.assertEqual(diag["scalar_index"], decision.selected_index)
        self.assertTrue(all(
            v == 0.0 for v in
            diag["objective_diff_pareto_minus_scalar"].values()))

    def test_scalar_pick_dominated_classified(self):
        # 标量权重把代价压得很低时，标量可选被支配者：
        # A 信息更高、代价更低、稳态收益不劣 → B 被 A 支配；
        # 但 w_cost 极大时标量反而... 构造：B 覆盖新颖度极高，
        # w_coverage 大使标量选 B，而 B 四维被 A 全面压过需
        # A 覆盖也不劣——改用余量项：标量含 0.1*margin 常数，
        # 不区分候选。直接构造账本验证分类逻辑。
        ledger = [
            {"index": 0, "action": {"type": "push"}, "feasible": True,
             "objectives": {"information_gain": 0.5,
                            "coverage_novelty": 1.0,
                            "homeostatic_benefit": 0.1, "cost": 2.0}},
            {"index": 1, "action": {"type": "toggle"}, "feasible": True,
             "objectives": {"information_gain": 0.4,
                            "coverage_novelty": 0.9,
                            "homeostatic_benefit": 0.05, "cost": 3.0}},
        ]
        # w_info 负权重为病态构造，仅验证 dominated 分类通路
        intrinsic = IntrinsicMotivation(w_info=-1.0, w_coverage=0.0,
                                        w_cost=0.0)
        diag = intrinsic.fork_diagnostic(ledger, margin=0.5)
        self.assertFalse(diag["agree"])
        self.assertEqual(diag["cause"], "scalar_pick_dominated")
        self.assertEqual(diag["scalar_pick_pareto_rank"], 1)
        diff = diag["objective_diff_pareto_minus_scalar"]
        self.assertAlmostEqual(diff["information_gain"], 0.1)
        self.assertAlmostEqual(diff["cost"], -1.0)  # Pareto 更便宜

    def test_both_front_preference_sacrifice_dims(self):
        # 余粮紧（amplitude 低）：Pareto 偏稳态/低代价，
        # 标量仍按信息增益主导选高信息高代价者；两者同在前沿
        cheap = _proposal(0, info=0.2, cost=2.0,
                          action_type="toggle")
        pricey = _proposal(1, info=0.6, cost=5.0)
        _, _, diag = self._diagnose([cheap, pricey], margin=0.0)
        self.assertFalse(diag["agree"], diag)
        self.assertEqual(diag["cause"], "both_front_preference")
        self.assertEqual(diag["pareto_action"], "toggle")
        self.assertEqual(diag["scalar_action"], "push")
        diff = diag["objective_diff_pareto_minus_scalar"]
        # 牺牲维：Pareto 让出信息增益，换低代价
        self.assertLess(diff["information_gain"], 0.0)
        self.assertLess(diff["cost"], 0.0)
        self.assertGreater(
            diag["scalar_score_gap_scalar_minus_pareto"], 0.0)

    def test_no_feasible_returns_none_and_summary(self):
        intrinsic = IntrinsicMotivation()
        self.assertIsNone(intrinsic.fork_diagnostic([], 0.5))
        self.assertIsNone(intrinsic.fork_diagnostic(
            [{"index": 0, "action": {"type": "push"},
              "feasible": False,
              "objectives": {"information_gain": 0.1,
                             "coverage_novelty": 0.0,
                             "homeostatic_benefit": 0.0,
                             "cost": 2.0}}], 0.5))
        summary = summarize_fork_diagnostics([])
        self.assertEqual(summary["n"], 0)
        self.assertIsNone(summary["agreement_rate"])


if __name__ == "__main__":
    unittest.main()
