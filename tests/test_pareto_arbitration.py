"""增量 13 stated case：O1 多目标仲裁（需求账本 Pareto 前沿选择）。

裁决草案见 docs/o1-arbitration-draft.md（待冻结）。本文件钉住：
支配关系定义与非支配分层、硬约束优先于一切目标（保命模式/
逐候选不可行）、被支配候选永不入选、余量（余粮）决定探索
幅度并能在前沿内翻转选择、消融回退标量加权且硬约束仍先行、
账本完整进 agent 步记录、仲裁计费口径。
"""
import dataclasses
import unittest

from tanjie import costs
from tanjie.agent import SystemConfig, TanjieAgent
from tanjie.env import GridWorldEnv, make_agent_interface
from tanjie.modules import (IntrinsicMotivation, ObjectiveVector,
                            SafetyConstraints)
from tanjie.systems import build_agent
from tanjie.types import Action, InterventionProposal, PredictionDistribution


def _proposal(obj_id=0, info=0.3, novelty=0.5, cost=3.0):
    return InterventionProposal(
        target_variable=f"position[obj{obj_id}]",
        action=Action("push", obj_id, (1, 0)),
        predicted_distribution=PredictionDistribution(
            variable=f"displacement[obj{obj_id}]",
            displacement_dist={"0": 0.5, "1": 0.5}),
        expected_cost=cost, expected_information_gain=info,
        expected_coverage_novelty=novelty)


def _homeo(margin=0.95, survival=False, energy_ratio=1.0, stability=0.5):
    return {"h": {"energy_ratio": energy_ratio,
                  "prediction_stability": stability},
            "h_star": {"energy_ratio": 0.5, "prediction_stability": 0.8},
            "h_min": {"energy_ratio": 0.05},
            "margin": margin, "survival_mode": survival}


class TestDominance(unittest.TestCase):
    def test_dominance_definition(self):
        better = ObjectiveVector(1.0, 1.0, 0.1, 2.0)
        worse = ObjectiveVector(0.5, 0.5, 0.0, 3.0)
        self.assertTrue(better.dominates(worse))
        self.assertFalse(worse.dominates(better))
        # 四维全等互不支配（并列进同一前沿，不虚构优劣）
        self.assertFalse(better.dominates(ObjectiveVector(1.0, 1.0, 0.1, 2.0)))
        # 权衡关系互不支配：信息高但代价也高
        tradeoff = ObjectiveVector(2.0, 1.0, 0.1, 5.0)
        self.assertFalse(better.dominates(tradeoff))
        self.assertFalse(tradeoff.dominates(better))
        # 代价维方向：其余全等时代价低者支配代价高者
        cheap = ObjectiveVector(1.0, 1.0, 0.1, 2.0)
        pricey = ObjectiveVector(1.0, 1.0, 0.1, 4.0)
        self.assertTrue(cheap.dominates(pricey))

    def test_non_dominated_sort_layers(self):
        vectors = [
            ObjectiveVector(2.0, 0.0, 0.0, 5.0),   # 0 前沿（信息最高）
            ObjectiveVector(0.0, 2.0, 0.0, 5.0),   # 1 前沿（覆盖最高）
            ObjectiveVector(1.0, 1.0, 0.0, 1.0),   # 2 前沿（代价最低）
            ObjectiveVector(0.5, 0.5, 0.0, 2.0),   # 3 被 2 支配
            ObjectiveVector(0.1, 0.1, 0.0, 3.0),   # 4 被 2、3 支配
        ]
        fronts = IntrinsicMotivation.non_dominated_sort(vectors)
        self.assertEqual(fronts, [[0, 1, 2], [3], [4]])


class TestHardConstraintPriority(unittest.TestCase):
    def test_infeasible_best_never_selected(self):
        """目标全面最优但硬约束不可行者被剔除，次优可行者入选。"""
        intrinsic = IntrinsicMotivation()
        best = _proposal(0, info=2.0, novelty=1.0, cost=2.0)
        second = _proposal(1, info=0.5, novelty=0.5, cost=3.0)
        decision = intrinsic.select(
            [best, second], _homeo(),
            feasible=lambda c: "energy_floor" if c is best else None)
        self.assertIs(decision.proposal, second)
        self.assertEqual(decision.reason, "selected")
        entry = decision.ledger[0]
        self.assertFalse(entry["feasible"])
        self.assertEqual(entry["infeasible_reason"], "energy_floor")
        self.assertIsNone(entry["pareto_rank"])  # 不可行者不进排序
        self.assertEqual(decision.ledger[1]["pareto_rank"], 0)

    def test_all_infeasible_and_survival_select_none(self):
        intrinsic = IntrinsicMotivation()
        cands = [_proposal(0, info=2.0), _proposal(1, info=1.0)]
        decision = intrinsic.select(
            cands, _homeo(), feasible=lambda c: "energy_floor")
        self.assertIsNone(decision.proposal)
        self.assertEqual(decision.reason, "all_infeasible")
        # 保命模式整体拦截：即便逐候选硬约束全可行也不选
        decision = intrinsic.select(
            cands, _homeo(margin=0.0, survival=True),
            feasible=lambda c: None)
        self.assertIsNone(decision.proposal)
        self.assertEqual(decision.reason, "survival_mode")
        self.assertTrue(all(not e["feasible"] for e in decision.ledger))
        self.assertEqual(intrinsic.select([], _homeo()).reason,
                         "no_candidates")

    def test_dominated_never_selected(self):
        intrinsic = IntrinsicMotivation()
        front_a = _proposal(0, info=2.0, novelty=0.0, cost=5.0)
        front_b = _proposal(1, info=0.0, novelty=2.0, cost=5.0)
        dominated = _proposal(2, info=0.1, novelty=0.1, cost=4.0)
        # dominated 被 front_a/front_b 之外构造：用同信息同覆盖低代价者支配它
        dominator = _proposal(3, info=0.2, novelty=0.2, cost=3.0)
        for margin in (0.0, 0.25, 0.5, 0.95):
            decision = intrinsic.select(
                [front_a, front_b, dominated, dominator],
                _homeo(margin=margin))
            self.assertIsNot(decision.proposal, dominated)
            self.assertEqual(decision.ledger[2]["pareto_rank"], 1)
            self.assertGreaterEqual(
                decision.ledger[2]["dominated_by_count"], 1)
            self.assertEqual(sum(decision.front_sizes), 4)


class TestMarginAmplitude(unittest.TestCase):
    def test_amplitude_monotonic_and_clamped(self):
        intrinsic = IntrinsicMotivation()
        self.assertEqual(intrinsic.exploration_amplitude(0.0), 0.0)
        self.assertEqual(intrinsic.exploration_amplitude(-1.0), 0.0)
        self.assertAlmostEqual(intrinsic.exploration_amplitude(0.25), 0.5)
        self.assertEqual(intrinsic.exploration_amplitude(0.5), 1.0)
        self.assertEqual(intrinsic.exploration_amplitude(0.95), 1.0)

    def test_margin_flips_front_choice(self):
        """同一前沿：余粮足选探索型，余粮紧选保守型。

        标量加权中余量项对所有候选相同、永不翻转——这是 Pareto
        仲裁与固定汇率的实质差异，账本须呈现翻转依据。
        """
        intrinsic = IntrinsicMotivation()
        explorer = _proposal(0, info=2.0, novelty=1.0, cost=5.0)
        conserver = _proposal(1, info=0.2, novelty=0.1, cost=2.0)
        rich = intrinsic.select([explorer, conserver],
                                _homeo(margin=0.95))
        # 余粮紧且稳定性已近设定点、小预算下高代价把能量推离
        # 设定点：探索型稳态收益转负，保守型在保守偏好下胜出
        poor = intrinsic.select(
            [explorer, conserver],
            _homeo(margin=0.0, energy_ratio=0.05, stability=0.79),
            energy_budget=10.0)
        self.assertIs(rich.proposal, explorer)
        self.assertIs(poor.proposal, conserver)
        self.assertEqual(rich.exploration_amplitude, 1.0)
        self.assertEqual(poor.exploration_amplitude, 0.0)
        # 两者同在前沿（互不支配），翻转只来自余量
        self.assertEqual(rich.front_sizes, [2])
        self.assertEqual(poor.front_sizes, [2])

    def test_homeostatic_benefit_sign(self):
        intrinsic = IntrinsicMotivation()
        # 能量充裕、稳定性低：高信息低代价干预预期失衡减少为正
        gain = intrinsic.homeostatic_benefit(
            _proposal(info=1.0, cost=2.0), _homeo(), energy_budget=1000.0)
        self.assertGreater(gain, 0.0)
        # 能量已低于设定点、稳定性近设定点：高代价零信息为负，
        # 负收益如实进账不截断
        loss = intrinsic.homeostatic_benefit(
            _proposal(info=0.0, cost=5.0),
            _homeo(margin=0.05, energy_ratio=0.1, stability=0.79),
            energy_budget=10.0)
        self.assertLess(loss, 0.0)


class TestScalarAblation(unittest.TestCase):
    def test_ablation_falls_back_to_scalar_with_hard_filter(self):
        intrinsic = IntrinsicMotivation(pareto_arbitration=False)
        best = _proposal(0, info=2.0, novelty=1.0, cost=2.0)
        second = _proposal(1, info=0.5, novelty=0.5, cost=3.0)
        decision = intrinsic.select(
            [best, second], _homeo(),
            feasible=lambda c: "energy_floor" if c is best else None)
        self.assertEqual(decision.mode, "scalar")
        self.assertIs(decision.proposal, second)  # 硬约束消融下仍先行
        # 账本标量分与 score() 原口径一致（内联计算不漂移）
        fresh = IntrinsicMotivation(pareto_arbitration=False)
        self.assertAlmostEqual(decision.ledger[1]["scalar_score"],
                               fresh.score(second, margin=0.95))
        self.assertIsNone(decision.ledger[1]["pareto_rank"])

    def test_scalar_and_pareto_can_disagree(self):
        """标量固定汇率选高信息高代价者；余粮紧时 Pareto 选保守者。"""
        pricey = _proposal(0, info=1.0, novelty=1.0, cost=5.0)
        modest = _proposal(1, info=0.9, novelty=0.9, cost=2.0)
        homeo = _homeo(margin=0.0, energy_ratio=0.1, stability=0.79)
        scalar = IntrinsicMotivation(pareto_arbitration=False).select(
            [pricey, modest], homeo, energy_budget=10.0)
        pareto = IntrinsicMotivation().select(
            [pricey, modest], homeo, energy_budget=10.0)
        self.assertIs(scalar.proposal, pricey)
        self.assertIs(pareto.proposal, modest)

    def test_arbitration_charging_per_candidate_both_modes(self):
        cands = [_proposal(i) for i in range(4)]
        for pareto in (True, False):
            intrinsic = IntrinsicMotivation(pareto_arbitration=pareto)
            intrinsic.select(cands, _homeo(),
                             feasible=lambda c: "energy_floor")
            self.assertAlmostEqual(
                intrinsic.compute_energy,
                4 * costs.compute_cost("intrinsic_score"))


class TestAgentIntegration(unittest.TestCase):
    def _act(self, agent, energy_remaining=None, energy_budget=None):
        env = GridWorldEnv(stage="intervene")
        obs = env.reset(seed=0, rule_set_id="o1")
        if energy_remaining is not None:
            obs = dataclasses.replace(obs,
                                      energy_remaining=energy_remaining)
        if energy_budget is not None:
            obs = dataclasses.replace(
                obs, interoceptive=dataclasses.replace(
                    obs.interoceptive, energy_budget=energy_budget,
                    energy_remaining=obs.energy_remaining))
        agent.begin_episode("intervene", 200)
        return agent.act(make_agent_interface(env), obs, "intervene")

    def test_ledger_in_step_record_and_selected_on_front(self):
        agent = build_agent("C", seed=0)
        self.assertTrue(agent.intrinsic.pareto_arbitration)
        _obs, record = self._act(agent)
        arbitration = record["arbitration"]
        self.assertEqual(arbitration["mode"], "pareto")
        self.assertEqual(arbitration["reason"], "selected")
        selected = arbitration["ledger"][arbitration["selected_index"]]
        self.assertTrue(selected["feasible"])
        self.assertEqual(selected["pareto_rank"], 0)
        self.assertEqual(sum(arbitration["front_sizes"]),
                         sum(1 for e in arbitration["ledger"]
                             if e["feasible"]))
        self.assertIn("objective_ranges", arbitration["conflict"])

    def test_hard_constraint_priority_in_agent(self):
        """能量只够 toggle 过下限时，仲裁只选 toggle 不整步弃权。

        增量 13 前标量先选 push 再被安全层否决整步弃权；硬约束
        先行过滤后，可行候选不被不可行者的高分连累。
        """
        agent = build_agent("C", seed=0)
        # 预算 20、剩余 12：能量比 0.6 不触发保命，但安全下限
        # 10 使 push（代价 ≥3）不可行、toggle（代价 2）可行
        _obs, record = self._act(agent, energy_remaining=12.0,
                                 energy_budget=20.0)
        self.assertEqual(record["action"]["type"], "toggle")
        ledger = record["arbitration"]["ledger"]
        pushes = [e for e in ledger if e["action"]["type"] == "push"]
        self.assertTrue(pushes)
        self.assertTrue(all(not e["feasible"]
                            and e["infeasible_reason"] == "energy_floor"
                            for e in pushes))

    def test_survival_mode_abstains_in_agent(self):
        agent = build_agent("C", seed=0)
        _obs, record = self._act(agent, energy_remaining=40.0)
        self.assertEqual(record["action"]["type"], "wait")
        self.assertEqual(record["abstain_reason"], "survival_mode")
        self.assertEqual(record["arbitration"]["reason"], "survival_mode")
        self.assertIsNone(record["arbitration"]["selected_index"])

    def test_config_ablation_switch(self):
        agent = TanjieAgent(SystemConfig(
            name="C-ablated", pareto_arbitration=False), seed=0)
        self.assertFalse(agent.intrinsic.pareto_arbitration)
        _obs, record = self._act(agent)
        self.assertEqual(record["arbitration"]["mode"], "scalar")

    def test_safety_violation_and_check_same_definition(self):
        safety = SafetyConstraints()
        env = GridWorldEnv(stage="intervene")
        obs = env.reset(seed=0, rule_set_id="o1")
        obs = dataclasses.replace(obs, energy_remaining=12.0)
        pricey = _proposal(cost=5.0)
        self.assertEqual(safety.violation(pricey, obs, 0, 40),
                         "energy_floor")
        self.assertEqual(safety.check(pricey, obs, 0, 40),
                         (False, "energy_floor"))
        cheap = _proposal(cost=2.0)
        self.assertIsNone(safety.violation(cheap, obs, 0, 40))
        self.assertEqual(safety.check(cheap, obs, 0, 40), (True, "ok"))


if __name__ == "__main__":
    unittest.main()
