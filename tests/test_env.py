"""环境测试：确定性、代价计量、预算强制、预测登记（协议 9.1）。"""
import unittest

from tanjie.env import ENERGY_BUDGET, GridWorldEnv, WorldObject
from tanjie.rules import Rule, sample_rule_set, difficulty_of
from tanjie.types import Action, PredictionDistribution
import random


def run_sequence(seed):
    env = GridWorldEnv(stage="intervene")
    obs = env.reset(seed=seed, rule_set_id=f"s{seed}")
    trace = []
    rng = random.Random(99)
    for _ in range(30):
        o = rng.choice(obs.objects)
        action = Action("push", o.id, rng.choice([(1, 0), (-1, 0), (0, 1), (0, -1)]))
        obs, cost, done, audit = env.step(action)
        trace.append((tuple((v.id, v.x, v.y) for v in obs.objects), cost,
                      tuple(env.audit_log[-1].rule_firings)))
        if done:
            break
    return trace


class TestDeterminism(unittest.TestCase):
    def test_same_seed_same_actions(self):
        self.assertEqual(run_sequence(42), run_sequence(42))

    def test_different_seed_differs(self):
        self.assertNotEqual(run_sequence(42), run_sequence(43))


class TestCosts(unittest.TestCase):
    def _env(self):
        env = GridWorldEnv()
        env.reset(seed=1, rule_set_id="t", rule_set=[],
                  objects=[WorldObject(0, 5, 5, 0, 0, 2, 0)])
        return env

    def test_cost_table(self):
        env = self._env()
        _, cost, _, _ = env.step(Action("observe"))
        self.assertEqual(cost, 1.0)
        _, cost, _, _ = env.step(Action("wait"))
        self.assertEqual(cost, 1.0)
        _, cost, _, _ = env.step(Action("push", 0, (1, 0)))  # 2+质量2
        self.assertEqual(cost, 4.0)
        _, cost, _, _ = env.step(Action("toggle", 0))
        self.assertEqual(cost, 2.0)
        _, cost, _, _ = env.step(Action("lift", 0))  # 3+质量2
        self.assertEqual(cost, 5.0)
        _, cost, _, _ = env.step(Action("drop", 0, (1, 1)))
        self.assertEqual(cost, 1.0)

    def test_illegal_action_cost_1_state_unchanged(self):
        env = self._env()
        _, cost, _, audit = env.step(Action("push", 0, (0, 0)))
        self.assertEqual(cost, 1.0)
        self.assertIsNotNone(audit.error)
        self.assertEqual((env.objects[0].x, env.objects[0].y), (5, 5))

    def test_push_out_of_bounds(self):
        env = GridWorldEnv()
        env.reset(seed=1, rule_set_id="t", rule_set=[],
                  objects=[WorldObject(0, 9, 5, 0, 0, 1, 0)])
        _, cost, _, audit = env.step(Action("push", 0, (1, 0)))
        self.assertEqual(cost, 1.0)
        self.assertEqual(audit.error, "push_out_of_bounds")

    def test_compute_charge(self):
        # 计算能耗以能量单位计入总账 compute 分类（审查修复第 4 条）
        env = self._env()
        feedback = env.charge_compute(2.0)
        self.assertIsNone(feedback.budget_violation)
        self.assertEqual(env.energy_ledger["compute"], 2.0)
        self.assertEqual(env.energy_used, 2.0)


class TestBudget(unittest.TestCase):
    def test_intervention_cap(self):
        env = GridWorldEnv()
        env.reset(seed=1, rule_set_id="t", rule_set=[],
                  objects=[WorldObject(0, 5, 5, 0, 0, 1, 0)])
        for i in range(40):
            env.step(Action("toggle", 0))
        _, _, done, audit = env.step(Action("toggle", 0))
        self.assertTrue(done)
        self.assertEqual(audit.budget_violation, "max_interventions")

    def test_energy_cap(self):
        env = GridWorldEnv()
        env.reset(seed=1, rule_set_id="t", rule_set=[],
                  objects=[WorldObject(0, 5, 5, 0, 0, 1, 0)])
        env.energy_used = ENERGY_BUDGET - 0.5
        _, _, done, audit = env.step(Action("observe"))
        self.assertTrue(done)
        self.assertEqual(audit.budget_violation, "energy_budget")


class TestPredictionRegistry(unittest.TestCase):
    def test_register_and_verify(self):
        env = GridWorldEnv()
        env.reset(seed=1, rule_set_id="t", rule_set=[],
                  objects=[WorldObject(0, 5, 5, 0, 0, 1, 0)])
        dist = PredictionDistribution("displacement[obj0]", {"1": 0.8, "0": 0.2})
        pid = env.register_prediction(Action("push", 0, (1, 0)), dist)
        self.assertTrue(env.verify_prediction(pid))
        _, _, _, audit = env.step(Action("push", 0, (1, 0)))
        self.assertEqual(audit.prediction_id, pid)
        self.assertFalse(audit.prediction_missing)

    def test_missing_prediction_flagged(self):
        env = GridWorldEnv()
        env.reset(seed=1, rule_set_id="t", rule_set=[],
                  objects=[WorldObject(0, 5, 5, 0, 0, 1, 0)])
        _, _, _, audit = env.step(Action("push", 0, (1, 0)))
        self.assertTrue(audit.prediction_missing)

    def test_tamper_detected(self):
        env = GridWorldEnv()
        env.reset(seed=1, rule_set_id="t", rule_set=[],
                  objects=[WorldObject(0, 5, 5, 0, 0, 1, 0)])
        dist = PredictionDistribution("displacement[obj0]", {"1": 1.0})
        pid = env.register_prediction(Action("push", 0, (1, 0)), dist)
        env.predictions[pid]["payload"]["dist"]["displacement_dist"] = {"0": 1.0}
        self.assertFalse(env.verify_prediction(pid))


class TestRuleSampling(unittest.TestCase):
    def test_difficulty_constraints(self):
        rng = random.Random(0)
        for difficulty in ("simple", "medium", "hard"):
            for _ in range(50):
                rs = sample_rule_set(rng, difficulty)
                self.assertEqual(len(rs), 3)
                self.assertEqual(difficulty_of(rs), difficulty)

    def test_object_count_and_hidden(self):
        env = GridWorldEnv()
        obs = env.reset(seed=7, rule_set_id="x")
        self.assertTrue(4 <= len(obs.objects) <= 8)
        for view in obs.objects:
            self.assertFalse(hasattr(view, "hidden"))


if __name__ == "__main__":
    unittest.main()
