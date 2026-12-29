"""审查修复 A（接口收窄）+ 第 4-6 条 stated case 测试。

A. 窄接口结构上不可达环境内部字段。
B. 计算计量：常数表集中可哈希、计算超限预算违规、回滚进总账、
   总账 = 动作 + 计算 + 回滚 + 巩固。
C. 结构可塑性：沙盒留出验证真实比较、C 学到 F 学不到的条件结构、
   不改善拒绝提交并回滚收费。
D. 指标：TOST 冻结界、弃权可触发且率 ≤30%、观察关探针评分与
   规则陈述 F1、预训练能耗按实际步均成本。
"""
import math
import unittest

from tanjie import costs, metrics
from tanjie.env import ENERGY_BUDGET, GridWorldEnv, WorldObject, make_agent_interface
from tanjie.modules import StructuralCausalModel, StructuralPlasticity
from tanjie.rules import Rule
from tanjie.runner import run_episode, run_experiment
from tanjie.systems import build_agent
from tanjie.types import Action, AttributionDiagnosis


class TestNarrowInterface(unittest.TestCase):
    def _interface(self):
        env = GridWorldEnv()
        env.reset(seed=1, rule_set_id="narrow",
                  rule_set=[Rule("R1-0", "R1", predicate={"color": 0},
                                 params={"k": 2})],
                  objects=[WorldObject(0, 5, 5, 0, 0, 1, 1)])
        return env, make_agent_interface(env)

    def test_interface_has_no_env_internals(self):
        env, interface = self._interface()
        for attr in ("audit_log", "rules", "objects", "delayed", "predictions",
                     "hidden", "reset", "env", "_env", "shift_record",
                     "energy_ledger", "verify_prediction"):
            self.assertFalse(hasattr(interface, attr), attr)
        # 无 __dict__、无实例属性可达环境对象
        with self.assertRaises(TypeError):
            vars(interface)
        self.assertEqual(interface.__slots__, ("__weakref__",))
        # 方法是接口自身的方法，闭包不携带环境
        self.assertIs(interface.step.__self__, interface)
        self.assertIsNone(interface.step.__func__.__closure__)
        # 不可动态挂载属性把环境塞回去
        with self.assertRaises(AttributeError):
            interface.env = env

    def test_interface_still_works(self):
        env, interface = self._interface()
        from tanjie.types import PredictionDistribution
        pid = interface.register_prediction(
            Action("push", 0, (1, 0)),
            PredictionDistribution("displacement[obj0]", {"2": 0.8, "1": 0.2}))
        obs, cost, done, feedback = interface.step(Action("push", 0, (1, 0)))
        self.assertEqual(feedback.prediction_id, pid)
        self.assertEqual(interface.interventions_used, 1)
        self.assertLess(interface.energy_remaining, ENERGY_BUDGET)


class TestComputeMetering(unittest.TestCase):
    def test_cost_table_centralized_and_hashable(self):
        self.assertTrue(costs.COMPUTE_ENERGY_COSTS)
        h1 = costs.compute_cost_config_hash()
        self.assertEqual(h1, costs.compute_cost_config_hash())
        self.assertEqual(len(h1), 64)
        with self.assertRaises(KeyError):
            costs.compute_cost("nonexistent_operation")
        # 量级：单步规划核心项与动作代价（push 3-5）同量级
        planning = (costs.compute_cost("candidate_generation", 20)
                    + costs.compute_cost("intrinsic_score", 20)
                    + costs.compute_cost("scm_predict", 6))
        self.assertTrue(1.0 < planning < 6.0, planning)

    def test_compute_overrun_triggers_budget_violation(self):
        env = GridWorldEnv()
        env.reset(seed=1, rule_set_id="t", rule_set=[],
                  objects=[WorldObject(0, 5, 5, 0, 0, 1, 0)])
        interface = make_agent_interface(env)
        # 步内规划计算超限：与动作超限同等处理
        _, _, done, feedback = interface.step(
            Action("observe"), compute_energy=ENERGY_BUDGET)
        self.assertTrue(done)
        self.assertEqual(feedback.budget_violation, "energy_budget")
        self.assertEqual(env.energy_used, 0.0)  # 超限不计费

    def test_charge_energy_overrun_and_ledger(self):
        env = GridWorldEnv()
        env.reset(seed=1, rule_set_id="t", rule_set=[],
                  objects=[WorldObject(0, 5, 5, 0, 0, 1, 0)])
        interface = make_agent_interface(env)
        interface.step(Action("push", 0, (1, 0)), compute_energy=3.0)
        interface.charge_energy(21.0, "rollback")
        interface.charge_energy(1.5, "consolidation")
        ledger = env.energy_ledger
        self.assertEqual(ledger["action"], 3.0)       # push 2+质量1
        self.assertEqual(ledger["compute"], 3.0)
        self.assertEqual(ledger["rollback"], 21.0)    # 回滚 20+计算 1
        self.assertEqual(ledger["consolidation"], 1.5)
        self.assertAlmostEqual(env.energy_used, sum(ledger.values()))
        feedback = interface.charge_energy(ENERGY_BUDGET, "compute")
        self.assertEqual(feedback.budget_violation, "energy_budget")
        self.assertTrue(env.done)

    def test_episode_ledger_sums_to_total(self):
        result = run_experiment("C", master_seed=0, episodes_per_stage=1,
                                max_steps=60)
        for episodes in result["stage_results"].values():
            for ep in episodes:
                self.assertAlmostEqual(
                    ep["energy_used"], sum(ep["energy_ledger"].values()), places=6)
                self.assertAlmostEqual(
                    ep["energy_used"],
                    ep["action_energy"] + ep["compute_energy"]
                    + ep["rollback_energy"] + ep["consolidation_energy"],
                    places=6)
        self.assertEqual(result["compute_cost_config_hash"],
                         costs.compute_cost_config_hash())


def _events(mass_outcome_pairs, color=0, shape=0):
    return [{"color": color, "shape": shape, "mass": mass,
             "outcome": outcome, "action": {"type": "push"},
             "evidence_source": "intervention"}
            for mass, outcome in mass_outcome_pairs]


class TestStructuralPlasticityReal(unittest.TestCase):
    def _diagnosis(self):
        return AttributionDiagnosis(
            residual_id="r-test", candidate_causes={"missing_variable": 1.0},
            conclusion="missing_variable", timestamp=100)

    def test_sandbox_commits_and_node_enters_prediction(self):
        """位移依赖质量：沙盒留出改善→提交→预测按质量分化；F 不能。"""
        pairs = [(1, "1"), (3, "2")] * 30  # mass1→1格，mass3→2格
        events = _events(pairs)
        scm_c = StructuralCausalModel()
        for e in events:
            scm_c.update_from_transition(e["color"], e["shape"],
                                         int(e["outcome"]), False, mass=e["mass"])
        before_1 = scm_c.predict_displacement(0, 0, mass=1)
        before_3 = scm_c.predict_displacement(0, 0, mass=3)
        self.assertEqual(before_1, before_3)  # 提交前边际模型无法分化

        plasticity = StructuralPlasticity(enabled=True)
        proposal = plasticity.propose_and_validate(scm_c, self._diagnosis(), events)
        result = proposal.sandbox_validation_result
        self.assertTrue(result["passed"], result)
        self.assertGreater(result["improvement_per_event"],
                           StructuralPlasticity.IMPROVEMENT_MARGIN)
        self.assertTrue(plasticity.commit(scm_c, proposal))
        after_1 = scm_c.predict_displacement(0, 0, mass=1)
        after_3 = scm_c.predict_displacement(0, 0, mass=3)
        self.assertGreater(after_1["1"], 0.7)
        self.assertGreater(after_3["2"], 0.7)
        self.assertNotEqual(after_1, after_3)

        # F 消融：可塑性关闭，同样数据预测仍不分化
        agent_f = build_agent("F")
        self.assertFalse(agent_f.plasticity.enabled)
        for e in events:
            agent_f.scm.update_from_transition(
                e["color"], e["shape"], int(e["outcome"]), False, mass=e["mass"])
        self.assertEqual(agent_f.scm.predict_displacement(0, 0, mass=1),
                         agent_f.scm.predict_displacement(0, 0, mass=3))

    def test_sandbox_rejects_without_improvement_and_rollback_charges(self):
        """位移与质量无关：留出不改善→拒绝提交，回滚收费 20+计算。"""
        events = _events([(1, "1"), (3, "1")] * 30)
        scm = StructuralCausalModel()
        plasticity = StructuralPlasticity(enabled=True)
        proposal = plasticity.propose_and_validate(scm, self._diagnosis(), events)
        result = proposal.sandbox_validation_result
        self.assertFalse(result["passed"], result)
        self.assertEqual(result["reason"], "no_holdout_improvement")
        self.assertFalse(plasticity.commit(scm, proposal))
        self.assertNotIn(StructuralCausalModel.CONDITIONAL_NODE, scm.active_nodes)
        charge = plasticity.rollback(scm)
        self.assertEqual(charge, costs.ROLLBACK_ENERGY
                         + costs.compute_cost("rollback_compute"))
        self.assertEqual(plasticity.rollback_count, 1)

    def test_sandbox_insufficient_data_no_false_pass(self):
        scm = StructuralCausalModel()
        plasticity = StructuralPlasticity(enabled=True)
        proposal = plasticity.propose_and_validate(
            scm, self._diagnosis(), _events([(1, "1")] * 6))
        self.assertFalse(proposal.sandbox_validation_result["passed"])
        self.assertEqual(proposal.sandbox_validation_result["reason"],
                         "insufficient_data")


class TestMetricFixes(unittest.TestCase):
    def test_tost_bound_is_frozen_not_data_dependent(self):
        # 同均值差、不同观测标准差：界恒为冻结原始界
        tight = metrics.tost_equivalence([1.0] * 20, [1.01] * 20)
        noisy_a = [1.0 + (0.5 if i % 2 else -0.5) for i in range(20)]
        noisy_b = [1.01 + (-0.5 if i % 2 else 0.5) for i in range(20)]
        noisy = metrics.tost_equivalence(noisy_a, noisy_b)
        self.assertEqual(tight["bound"], metrics.TOST_RAW_BOUND)
        self.assertEqual(noisy["bound"], metrics.TOST_RAW_BOUND)
        self.assertAlmostEqual(metrics.TOST_RAW_BOUND, 0.35 * 0.15)
        self.assertTrue(tight["equivalent"])    # 差 0.01 在界内且精确
        self.assertFalse(noisy["equivalent"])   # 同均值差但不确定性大

    def test_tost_hand_case(self):
        # diffs 恒为 0.10 > 界 0.0525：不等效；恒为 0.01 < 界：等效
        self.assertFalse(metrics.tost_equivalence(
            [1.10] * 10, [1.0] * 10)["equivalent"])
        self.assertTrue(metrics.tost_equivalence(
            [1.01] * 10, [1.0] * 10)["equivalent"])

    def test_abstention_triggers_and_rate_capped(self):
        agent = build_agent("C", seed=0)
        # 先验分布最大概率约 0.545 < 阈值 0.55：可触发
        prior = agent.scm.predict_displacement(0, 0, mass=1)
        self.assertTrue(agent.uncertainty.should_abstain(prior))
        result = run_experiment("C", master_seed=0, episodes_per_stage=1,
                                max_steps=200)
        for episodes in result["stage_results"].values():
            for ep in episodes:
                self.assertLessEqual(ep["abstention_rate"], 0.30 + 1e-9)
        intervene = result["stage_results"]["intervene"][0]
        self.assertGreater(intervene["abstention_rate"], 0.0)
        selectivity = intervene["abstention_selectivity"]
        self.assertGreater(selectivity["abstained"]["n"], 0)
        self.assertLess(selectivity["abstained"]["mean"],
                        selectivity["acted"]["mean"])

    def test_observe_stage_probe_scored_and_statement_f1(self):
        agent = build_agent("A", seed=0)
        ep = run_episode(agent, "observe", seed=3, max_steps=30)
        self.assertEqual(ep["probe_count"], 30)
        self.assertFalse(math.isnan(ep["brier"]))  # 观察关有分数
        self.assertEqual(ep["brier_scope_episode"],
                         "observe_counterfactual_probe")
        self.assertIsNotNone(ep["rule_statement_score"])
        self.assertTrue(0.0 <= ep["rule_statement_score"]["f1"] <= 1.0)

    def test_rule_statement_f1_hand(self):
        score = metrics.rule_statement_f1(
            {"R1[color=0]": {"k": 2}, "R2[color=1]": {}}, ["R1", "R3"])
        self.assertAlmostEqual(score["precision"], 0.5)
        self.assertAlmostEqual(score["recall"], 0.5)
        self.assertAlmostEqual(score["f1"], 0.5)
        self.assertEqual(metrics.rule_statement_f1({}, ["R1"])["f1"], 0.0)
        self.assertEqual(metrics.rule_statement_f1({}, [])["f1"], 1.0)

    def test_pretrain_energy_actual_per_step(self):
        agent = build_agent("B-vis", seed=0)
        report = agent.pretrain(
            env_factory=lambda: GridWorldEnv(stage="intervene"), samples=3)
        self.assertGreater(report["steps"], 0)
        # 步均成本为实际动作+计算（push 动作本身 3-5），远高于旧近似 1/步
        self.assertGreater(report["energy_per_step"], 2.0)
        self.assertAlmostEqual(
            report["pretrain_energy"],
            report["energy_per_step"] * report["steps"], places=6)
        lo, hi = report["pretrain_energy_interval_95"]
        self.assertLessEqual(lo, report["pretrain_energy"])
        self.assertGreaterEqual(hi, report["pretrain_energy"])
        self.assertEqual(report["energy_basis"],
                         "actual_action_plus_compute_ledger")


if __name__ == "__main__":
    unittest.main()
