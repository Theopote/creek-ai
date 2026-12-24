"""增量 13/14 stated case：O1 多目标仲裁（需求账本 Pareto 前沿选择）。

裁决草案见 docs/o1-arbitration-draft.md（待冻结）。本文件钉住：
支配关系定义与非支配分层、硬约束优先于一切目标（保命模式/
逐候选不可行）、被支配候选永不入选、余量（余粮）决定探索
幅度并能在前沿内翻转选择、消融回退标量加权且硬约束仍先行、
账本完整进 agent 步记录、仲裁计费口径；增量 14 钉住决胜
确定性（同输入多次一致、候选顺序打乱时非全等者胜者不变、
全等者输入序决胜的差异明示）与权重记账字段。
"""
import dataclasses
import itertools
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


class TestTieBreakDeterminism(unittest.TestCase):
    """增量 14：决胜确定性。

    决胜序（modules.IntrinsicMotivation.select）：前沿内偏好 →
    信息增益 → 覆盖 → 稳态收益 → 低代价 → 输入序靠前。前五项
    均与候选顺序无关（归一化只用前沿极差、支配只看向量），
    故非全等候选打乱顺序胜者不变；仅四维全等（偏好亦全等）
    时输入序成为唯一区分，打乱后胜者随之改变——该差异是
    明示的确定性约定（选先出现者、不随机），账本中两候选
    目标/偏好/秩全等可复算，不是隐藏的顺序泄漏。
    """

    def _candidates(self):
        return [
            _proposal(0, info=2.0, novelty=1.0, cost=5.0),   # 探索型
            _proposal(1, info=0.2, novelty=0.1, cost=2.0),   # 保守型
            _proposal(2, info=0.3, novelty=2.0, cost=4.0),   # 覆盖型
            _proposal(3, info=0.1, novelty=0.1, cost=4.0),   # 被支配
            _proposal(4, info=3.0, novelty=2.0, cost=2.0),   # 硬约束不可行
        ]

    @staticmethod
    def _feasible(candidate):
        return "energy_floor" if candidate.action.obj_id == 4 else None

    def test_same_input_repeated_identical(self):
        cands = self._candidates()
        order_before = list(cands)
        intrinsic = IntrinsicMotivation()
        decisions = [intrinsic.select(cands, _homeo(margin=0.25),
                                      feasible=self._feasible)
                     for _ in range(20)]
        first = decisions[0].to_dict()
        for decision in decisions:
            self.assertIs(decision.proposal, decisions[0].proposal)
            self.assertEqual(decision.to_dict(), first)
        # 新实例同输入同结果（无隐藏状态/随机源参与决胜）
        fresh = IntrinsicMotivation().select(
            cands, _homeo(margin=0.25), feasible=self._feasible)
        self.assertEqual(fresh.to_dict(), first)
        # select 不改动输入列表顺序；重复调用只累积计费不改选择
        self.assertEqual(cands, order_before)
        self.assertAlmostEqual(
            intrinsic.compute_energy,
            20 * len(cands) * costs.compute_cost("intrinsic_score"))

    def test_shuffled_order_same_winner_across_margins(self):
        cands = self._candidates()
        cases = [(0.95, {}, 0), (0.25, {}, 0),
                 (0.0, {"energy_ratio": 0.05, "stability": 0.79}, 1)]
        for margin, kw, winner_id in cases:
            for perm in itertools.permutations(cands):
                decision = IntrinsicMotivation().select(
                    list(perm), _homeo(margin=margin, **kw),
                    energy_budget=10.0, feasible=self._feasible)
                self.assertEqual(decision.proposal.action.obj_id,
                                 winner_id)
                self.assertEqual(decision.front_sizes, [3, 1])
                # selected_index 随打乱移动到胜者所在位置
                self.assertEqual(
                    perm[decision.selected_index].action.obj_id, winner_id)

    def test_shuffled_ledger_per_candidate_invariant(self):
        cands = self._candidates()
        baseline = IntrinsicMotivation().select(
            cands, _homeo(margin=0.25), feasible=self._feasible)
        def by_obj(decision):
            return {e["action"]["obj_id"]: (
                        e["objectives"], e["feasible"],
                        e["infeasible_reason"], e["pareto_rank"],
                        e["dominated_by_count"], e["front_preference"])
                    for e in decision.ledger}
        expected = by_obj(baseline)
        for perm in itertools.permutations(cands):
            decision = IntrinsicMotivation().select(
                list(perm), _homeo(margin=0.25), feasible=self._feasible)
            # 逐候选账本（目标/可行性/秩/偏好）与顺序无关，
            # 只有 index 位置随输入序走
            self.assertEqual(by_obj(decision), expected)
            self.assertEqual([e["index"] for e in decision.ledger],
                             list(range(len(cands))))

    def test_non_dominated_sort_shuffle_membership_invariant(self):
        vectors = [
            ObjectiveVector(2.0, 0.0, 0.0, 5.0),
            ObjectiveVector(0.0, 2.0, 0.0, 5.0),
            ObjectiveVector(1.0, 1.0, 0.0, 1.0),
            ObjectiveVector(0.5, 0.5, 0.0, 2.0),
            ObjectiveVector(0.1, 0.1, 0.0, 3.0),
        ]
        expected = [{0, 1, 2}, {3}, {4}]
        for perm in itertools.permutations(range(len(vectors))):
            shuffled = [vectors[i] for i in perm]
            fronts = IntrinsicMotivation.non_dominated_sort(shuffled)
            # 层成员集合不变；层内顺序保持（打乱后的）输入序
            self.assertEqual([{perm[pos] for pos in front}
                              for front in fronts], expected)
            for front in fronts:
                self.assertEqual(front, sorted(front))

    def test_exact_tie_secondary_key_order_independent(self):
        """偏好精确并列时由信息增益决胜，与输入序无关。

        用等分偏好系数构造精确并列（生产系数 0.65 下并列点
        不落在简单数值上，此处只验决胜序机制本身）。
        """
        explorer = _proposal(0, info=2.0, novelty=0.0, cost=3.0)
        coverer = _proposal(1, info=0.0, novelty=2.0, cost=3.0)
        for order in ([explorer, coverer], [coverer, explorer]):
            intrinsic = IntrinsicMotivation()
            intrinsic.EXPLORE_INFO_SHARE = 0.5
            decision = intrinsic.select(order, _homeo(margin=0.95))
            prefs = [e["front_preference"] for e in decision.ledger]
            self.assertEqual(prefs[0], prefs[1])  # 精确并列
            self.assertIs(decision.proposal, explorer)  # 信息增益高者胜

    def test_fully_equal_candidates_input_order_decides(self):
        """四维全等：胜者恒为输入序靠前者，打乱后胜者随之改变。

        差异明示：两候选目标/偏好/秩在账本中全等，唯一区分
        是输入位置；selected_index 恒为 0。不随机、不按 obj_id
        排序——候选生成序因此是仲裁定义的一部分（附录 F.3）。
        """
        a = _proposal(10, info=1.0, novelty=1.0, cost=3.0)
        b = _proposal(11, info=1.0, novelty=1.0, cost=3.0)
        for order, winner in (([a, b], a), ([b, a], b)):
            decision = IntrinsicMotivation().select(order, _homeo())
            self.assertIs(decision.proposal, winner)
            self.assertEqual(decision.selected_index, 0)
            self.assertEqual(decision.front_sizes, [2])
            entries = decision.ledger
            self.assertEqual(entries[0]["objectives"],
                             entries[1]["objectives"])
            self.assertEqual(entries[0]["front_preference"],
                             entries[1]["front_preference"])
            self.assertEqual(entries[0]["pareto_rank"],
                             entries[1]["pareto_rank"])

    def test_scalar_ablation_determinism_and_tie_difference(self):
        cands = self._candidates()
        for perm in itertools.permutations(cands):
            decision = IntrinsicMotivation(
                pareto_arbitration=False).select(
                    list(perm), _homeo(), feasible=self._feasible)
            self.assertEqual(decision.proposal.action.obj_id, 0)
        # 标量分精确并列但目标不同：消融模式无次级决胜键，
        # 输入序靠前者胜（与 Pareto 次级键的差异明示，附录 F.4）
        a = _proposal(10, info=1.0, novelty=0.0, cost=2.0)
        b = _proposal(11, info=0.9, novelty=1.0, cost=2.0)
        for order, winner in (([a, b], a), ([b, a], b)):
            decision = IntrinsicMotivation(
                pareto_arbitration=False).select(order, _homeo())
            scores = [e["scalar_score"] for e in decision.ledger]
            self.assertEqual(scores[0], scores[1])
            self.assertIs(decision.proposal, winner)
            self.assertEqual(decision.selected_index, 0)

    def test_arbitration_parameters_recorded_in_ledger(self):
        """权重记账：版本/余粮/偏好/标量权重随每次仲裁进留档。"""
        decision = IntrinsicMotivation(w_coverage=0.25).select(
            self._candidates(), _homeo(margin=0.25),
            feasible=self._feasible)
        params = decision.to_dict()["parameters"]
        self.assertEqual(params["arbitration_version"],
                         IntrinsicMotivation.ARBITRATION_VERSION)
        self.assertEqual(params["margin_full"],
                         IntrinsicMotivation.MARGIN_FULL)
        self.assertEqual(params["homeostatic_gain_rate"],
                         IntrinsicMotivation.HOMEOSTATIC_GAIN_RATE)
        self.assertEqual(params["explore_info_share"],
                         IntrinsicMotivation.EXPLORE_INFO_SHARE)
        self.assertEqual(params["conserve_homeo_share"],
                         IntrinsicMotivation.CONSERVE_HOMEO_SHARE)
        self.assertEqual(params["scalar_weights"],
                         {"w_info": 1.0, "w_coverage": 0.25,
                          "w_homeostasis": 0.1, "w_cost": 0.01})
        # 消融模式同样记账（权重实际生效模式可复算）
        scalar = IntrinsicMotivation(pareto_arbitration=False).select(
            self._candidates(), _homeo(), feasible=self._feasible)
        self.assertEqual(scalar.to_dict()["parameters"], params | {
            "scalar_weights": {"w_info": 1.0, "w_coverage": 0.1,
                               "w_homeostasis": 0.1, "w_cost": 0.01}})


if __name__ == "__main__":
    unittest.main()
