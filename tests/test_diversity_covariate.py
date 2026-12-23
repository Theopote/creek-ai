"""规则类型多样性协变量（协议 v1.1 2.2/2.3、第 12 节前置欠账）。

简单难度 R1/R2 重复时多样性须低于三类型回合；runner summary
按阶段与难度聚合；协变量为评估方字段，智能体不可见。
"""
import math
import unittest

from tanjie.env import GridWorldEnv, make_agent_interface
from tanjie.rules import Rule, rule_type_diversity, sample_rule_set
from tanjie.runner import run_experiment
import random


def _rules(*types):
    return [Rule(f"{t}-{i}", t) for i, t in enumerate(types)]


class TestDiversityDefinition(unittest.TestCase):
    def test_simple_repeat_lower_than_three_types(self):
        simple = rule_type_diversity(_rules("R1", "R1", "R2"))
        three = rule_type_diversity(_rules("R1", "R2", "R3"))
        self.assertEqual(simple["rule_types"], ["R1", "R2"])
        self.assertEqual(simple["type_counts"], {"R1": 2, "R2": 1})
        self.assertEqual(simple["distinct_type_count"], 2)
        self.assertEqual(three["distinct_type_count"], 3)
        self.assertLess(simple["shannon_entropy_bits"],
                        three["shannon_entropy_bits"])
        self.assertLess(simple["effective_type_count"],
                        three["effective_type_count"])
        self.assertLess(simple["diversity_index"], three["diversity_index"])
        # 手算：三类型各一条 H=log2(3)，有效类型数=3
        self.assertAlmostEqual(three["shannon_entropy_bits"], math.log2(3))
        self.assertAlmostEqual(three["effective_type_count"], 3.0)
        self.assertAlmostEqual(simple["shannon_entropy_bits"],
                               -(2/3) * math.log2(2/3) - (1/3) * math.log2(1/3))

    def test_sampled_simple_never_exceeds_two_types(self):
        rng = random.Random(0)
        for _ in range(50):
            d = rule_type_diversity(sample_rule_set(rng, "simple"))
            self.assertLessEqual(d["distinct_type_count"], 2)
            self.assertEqual(d["rule_count"], 3)
        for diff in ("medium", "hard"):
            d = rule_type_diversity(sample_rule_set(rng, diff))
            self.assertEqual(d["distinct_type_count"], 3)

    def test_empty_rule_set_zero(self):
        d = rule_type_diversity([])
        self.assertEqual(d["distinct_type_count"], 0)
        self.assertEqual(d["shannon_entropy_bits"], 0.0)


class TestEvaluatorOnly(unittest.TestCase):
    def test_difficulty_not_agent_visible(self):
        env = GridWorldEnv(stage="intervene", difficulty="simple")
        obs = env.reset(seed=1)
        self.assertEqual(env.episode_difficulty, "simple")
        self.assertNotIn("difficulty", obs.to_dict())
        self.assertNotIn("rule_type_diversity", obs.to_dict())
        interface = make_agent_interface(env)
        for attr in ("episode_difficulty", "difficulty",
                     "rule_type_diversity", "rules"):
            self.assertFalse(hasattr(interface, attr), attr)


class TestRunnerAggregation(unittest.TestCase):
    def test_summary_fields_and_aggregation(self):
        result = run_experiment("C", master_seed=0, episodes_per_stage=3,
                                max_steps=10)
        for stage, entry in result["summary"].items():
            self.assertIn("rule_type_diversity", entry, stage)
            by_diff = entry["rule_type_diversity_by_difficulty"]
            self.assertEqual(set(by_diff), {"simple", "medium", "hard"})
            self.assertEqual(
                sum(v["episodes"] for v in by_diff.values()), 3, stage)
            self.assertEqual(entry["rule_type_diversity"]["episodes"], 3)
            # 简单难度分层多样性上限 2，其余恰为 3
            if by_diff["simple"]["episodes"]:
                self.assertLessEqual(
                    by_diff["simple"]["distinct_type_count_mean"], 2)
            for diff in ("medium", "hard"):
                if by_diff[diff]["episodes"]:
                    self.assertEqual(
                        by_diff[diff]["distinct_type_count_mean"], 3)
        cov = result["rule_type_diversity_covariate"]
        self.assertIn("definition", cov)
        self.assertEqual(
            sum(v["episodes"] for v in cov["by_difficulty"].values()), 12)
        self.assertEqual(set(cov["by_stage_and_difficulty"]),
                         {"observe", "intervene", "transfer", "shift"})
        # 回合级字段
        ep = result["stage_results"]["observe"][0]
        self.assertIn(ep["difficulty"], {"simple", "medium", "hard"})
        self.assertEqual(ep["rule_type_diversity"]["rule_count"], 3)
        self.assertIn("rule_type_diversity_final", ep)


if __name__ == "__main__":
    unittest.main()
