"""八系统冒烟（协议 9.3、9.4）：小规模跑通无崩溃、预算计数正确、消融开关生效。"""
import unittest

from tanjie.runner import run_experiment
from tanjie.sealed import SealedAccessForbidden, forbidden_custodian
from tanjie.systems import SYSTEMS, build_agent


class TestSystemsSmoke(unittest.TestCase):
    def test_all_eight_systems_smoke(self):
        for system in SYSTEMS:
            with self.subTest(system=system):
                result = run_experiment(system, master_seed=0,
                                        episodes_per_stage=1, max_steps=30,
                                        pretrain_samples=3)
                self.assertEqual(set(result["summary"]),
                                 {"observe", "intervene", "transfer", "shift"})
                for stage, episodes in result["stage_results"].items():
                    for ep in episodes:
                        self.assertLessEqual(ep["interventions"], 40)
                        self.assertLessEqual(ep["steps"], 200)
                        self.assertEqual(ep["budget_violations"], [])
                        self.assertEqual(ep["prediction_missing_count"], 0)

    def test_a_no_intervention(self):
        result = run_experiment("A", master_seed=0, episodes_per_stage=1, max_steps=20)
        for episodes in result["stage_results"].values():
            for ep in episodes:
                self.assertEqual(ep["interventions"], 0)

    def test_e_random_intervenes(self):
        result = run_experiment("E", master_seed=0, episodes_per_stage=1, max_steps=20)
        self.assertGreater(
            result["summary"]["intervene"]["interventions_total"], 0)

    def test_f_plasticity_disabled(self):
        agent = build_agent("F")
        self.assertFalse(agent.plasticity.enabled)
        agent_c = build_agent("C")
        self.assertTrue(agent_c.plasticity.enabled)

    def test_b_vis_pretrain_report(self):
        result = run_experiment("B-vis", master_seed=0, episodes_per_stage=1,
                                max_steps=20, pretrain_samples=3)
        self.assertIsNotNone(result["pretrain_report"])
        self.assertEqual(result["pretrain_report"]["samples"], 3)
        self.assertGreater(result["pretrain_report"]["pretrain_energy"], 0)

    def test_b_oracle_placeholder_no_sealed_access(self):
        agent = build_agent("B-oracle")
        self.assertTrue(agent.config.placeholder)
        custodian = forbidden_custodian()
        with self.assertRaises(SealedAccessForbidden):
            custodian.draw_exam_rule_set(0)

    def test_reset_arm(self):
        result = run_experiment("C", master_seed=0, episodes_per_stage=1,
                                max_steps=20, carry_state=False)
        self.assertFalse(result["carry_state"])
        self.assertEqual(len(result["seed_manifest"]), 4)

    def test_state_machine_trace(self):
        agent = build_agent("C", seed=0)
        from tanjie.env import GridWorldEnv, make_agent_interface
        env = GridWorldEnv(stage="intervene")
        obs = env.reset(seed=0, rule_set_id="t")
        obs, record = agent.act(make_agent_interface(env), obs, "intervene")
        trace = record["state_trace"]
        self.assertEqual(trace[:3], ["OBSERVE", "PREDICT", "SELECT_INTERVENTION"])
        self.assertEqual(trace[-1], "EVALUATE")


if __name__ == "__main__":
    unittest.main()
