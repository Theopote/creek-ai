"""增量 20 stated case：Pareto 代价项脱离 (1-a) 缩放（Mlin 定夺 (a)）。

试点 d 分叉诊断：幅度 a≈0.989 饱和时旧式代价价格被 (1-a)
压到名义值约 1%、等于不计价，Pareto 为微小信息增益差系统性
多付代价。新式代价单独成项恒以标量同口径 w_cost 计价，幅度
只调信息/覆盖与稳态收益兑换；版本升 pareto-v3 并记账。
证据见 docs/pilot-2026-12-24d.md §2、复试点 pilot-2026-12-24e.md。
"""
import unittest

from tanjie.modules import IntrinsicMotivation, ObjectiveVector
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


class TestCostUnscaled(unittest.TestCase):
    def test_cost_coefficient_invariant_to_amplitude(self):
        # 同信息/覆盖/稳态收益、仅代价差 4：偏好差恒为
        # -w_cost*4，与幅度无关（旧式在 a=1 时差为 0）
        intrinsic = IntrinsicMotivation()
        cheap = ObjectiveVector(0.3, 0.0, 0.01, 1.0)
        pricey = ObjectiveVector(0.3, 0.0, 0.01, 5.0)
        for amplitude in (0.0, 0.5, 0.989, 1.0):
            diff = (intrinsic._front_preference(pricey, amplitude)
                    - intrinsic._front_preference(cheap, amplitude))
            self.assertAlmostEqual(
                diff, -intrinsic.w_cost * 4.0, places=12,
                msg=f"amplitude={amplitude}")

    def test_saturated_amplitude_still_prices_cost(self):
        # a=1（余粮饱和）：贵者信息仅高 0.01 nats、代价高 4，
        # 标量同口径代价差 0.04 > 增益差，应选便宜者；
        # 旧式此处代价项被 (1-a)=0 完全关掉、会选贵者
        pricey = _proposal(0, info=0.30, cost=5.0)
        cheap = _proposal(1, info=0.29, cost=1.0,
                          action_type="toggle")
        decision = IntrinsicMotivation().select(
            [pricey, cheap], _homeo(margin=0.95))
        self.assertEqual(decision.exploration_amplitude, 1.0)
        self.assertIs(decision.proposal, cheap)
        # 两者都在前沿（分叉/选择来自偏好计价而非支配剔除）
        self.assertEqual([e["pareto_rank"] for e in decision.ledger],
                         [0, 0])

    def test_amplitude_still_trades_info_vs_homeostasis(self):
        # 幅度仍调信息与稳态收益兑换：高信息低收益 vs
        # 低信息高收益（同代价），a=1 选前者、a=0 选后者
        intrinsic = IntrinsicMotivation()
        explorer = ObjectiveVector(0.4, 0.0, -0.05, 2.0)
        conserver = ObjectiveVector(0.1, 0.0, 0.05, 2.0)
        self.assertGreater(
            intrinsic._front_preference(explorer, 1.0),
            intrinsic._front_preference(conserver, 1.0))
        self.assertLess(
            intrinsic._front_preference(explorer, 0.0),
            intrinsic._front_preference(conserver, 0.0))

    def test_version_and_formula_accounting(self):
        decision = IntrinsicMotivation().select(
            [_proposal(0), _proposal(1, info=0.2)], _homeo())
        params = decision.to_dict()["parameters"]
        self.assertEqual(params["arbitration_version"],
                         "pareto-v3-cost-unscaled-draft")
        self.assertEqual(
            params["preference_formula"],
            "a*(w_info*ig+w_coverage*novelty)"
            "+(1-a)*homeostatic_benefit-w_cost*cost")
        # 标量消融模式同记新版本（旧留档按其所记版本复算）
        scalar = IntrinsicMotivation(pareto_arbitration=False).select(
            [_proposal(0), _proposal(1, info=0.2)], _homeo())
        self.assertEqual(
            scalar.to_dict()["parameters"]["arbitration_version"],
            "pareto-v3-cost-unscaled-draft")

    def test_fork_diagnostic_uses_unscaled_cost(self):
        # 同饱和场景：新式 Pareto 与标量同选便宜者，分叉消失
        intrinsic = IntrinsicMotivation()
        cands = [_proposal(0, info=0.30, cost=5.0),
                 _proposal(1, info=0.29, cost=1.0,
                           action_type="toggle")]
        decision = intrinsic.select(cands, _homeo(margin=0.95))
        diag = intrinsic.fork_diagnostic(
            decision.ledger, 0.95, decision.exploration_amplitude)
        self.assertTrue(diag["agree"])
        self.assertEqual(diag["pareto_index"], 1)
        self.assertEqual(diag["scalar_index"], 1)


if __name__ == "__main__":
    unittest.main()
