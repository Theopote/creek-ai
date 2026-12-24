"""增量 17 行为层转向测试：toggle 学习化、配额节奏、runner 诊断字段。

试点 docs/pilot-2026-12-24.md S6/S7/S8 + Mlin 三刀（toggle IG
高估封顶、配额阶段保留、C=F 触发率诊断）。
"""
import unittest
from dataclasses import replace

from tanjie.agent import TanjieAgent
from tanjie.modules import (ActiveIntervention, StructuralCausalModel,
                            UncertaintyEstimator)
from tanjie.runner import (_detection_latency_by_step, run_episode,
                           run_experiment)
from tanjie.systems import SYSTEMS, build_agent
from tanjie.types import Action, ObjectView, Observation


def _obs(step=0):
    return Observation(timestamp=step, step=step, energy_remaining=1000.0,
                       objects=[
        ObjectView(id=0, x=5, y=5, color=1, shape=2, mass=1),
        ObjectView(id=1, x=2, y=2, color=0, shape=0, mass=2)])


class TestToggleLearning(unittest.TestCase):
    def test_distribution_learns_from_outcomes(self):
        scm = StructuralCausalModel(hidden_posterior_enabled=False)
        dist0, n0 = scm.predict_toggle(1, 2)
        self.assertEqual(n0, 0)
        self.assertNotAlmostEqual(dist0["0"], 0.7)  # 不再硬编码
        for _ in range(30):
            scm.update_toggle(1, 2, 0, linked=False)
        dist1, n1 = scm.predict_toggle(1, 2)
        self.assertEqual(n1, 30)
        self.assertGreater(dist1["0"], 0.9)  # 计数学习 sharpen
        # 未见类别保持先验，不被其他类别污染
        dist_other, _ = scm.predict_toggle(3, 0)
        self.assertAlmostEqual(dist_other["0"], dist0["0"])

    def test_epistemic_decays_and_ig_capped(self):
        scm = StructuralCausalModel(hidden_posterior_enabled=False)
        unc = UncertaintyEstimator()
        ai = ActiveIntervention()
        toggles = [c for c in ai.candidates(_obs(), scm, unc)
                   if c.action.type == "toggle"]
        self.assertTrue(toggles)
        for c in toggles:
            self.assertLessEqual(c.expected_information_gain,
                                 ActiveIntervention.TOGGLE_IG_CAP)
        epi_before = toggles[0].predicted_distribution.epistemic
        for _ in range(40):
            scm.update_toggle(1, 2, 0, linked=False)
            scm.update_toggle(0, 0, 0, linked=False)
        toggles2 = [c for c in ai.candidates(_obs(), scm, unc)
                    if c.action.type == "toggle"]
        self.assertLess(toggles2[0].predicted_distribution.epistemic,
                        epi_before)
        self.assertLess(toggles2[0].expected_information_gain,
                        toggles[0].expected_information_gain)

    def test_toggle_outcome_not_always_zero_category(self):
        # update_toggle 记录真实位移类别（延迟/倒塌造成的移动进账）
        scm = StructuralCausalModel(hidden_posterior_enabled=False)
        for _ in range(10):
            scm.update_toggle(0, 1, 1, linked=True)
        dist, _ = scm.predict_toggle(0, 1)
        self.assertGreater(dist["1"], dist["0"])


class TestPacing(unittest.TestCase):
    def test_cap_schedule_reserves_post_shift_quota(self):
        agent = build_agent("C", seed=0)
        agent.begin_episode("shift", 200)
        self.assertEqual(agent._pacing_cap(39), 10)
        self.assertEqual(agent._pacing_cap(79), 20)   # 前段最多一半
        self.assertEqual(agent._pacing_cap(119), 27)  # 变天窗口内仍有配额
        self.assertEqual(agent._pacing_cap(199), 40)
        caps = [agent._pacing_cap(s) for s in range(200)]
        self.assertEqual(caps, sorted(caps))  # 单调不减

    def test_pacing_ablation_unlimited(self):
        cfg = replace(SYSTEMS["C"], intervention_pacing=False)
        agent = TanjieAgent(cfg, seed=0)
        agent.begin_episode("intervene", 200)
        self.assertEqual(agent._pacing_cap(0), 40)

    def test_episode_interventions_spread_across_steps(self):
        agent = build_agent("C", seed=1)
        result = run_episode(agent, "intervene", seed=12345, max_steps=200)
        steps = result["intervention_steps"]
        self.assertTrue(steps)
        self.assertLessEqual(len(steps), 40)
        self.assertGreater(max(steps), 120)  # 不再前 40 步耗尽
        self.assertGreater(result["interventions_after_step80"], 0)
        self.assertGreater(result["pacing_wait_steps"], 0)


class TestRunnerDiagnostics(unittest.TestCase):
    def test_episode_fields_present(self):
        agent = build_agent("C", seed=2)
        result = run_episode(agent, "intervene", seed=999, max_steps=200)
        self.assertIn("exploration_efficiency", result)
        self.assertIn("heldout_ll_before", result)
        self.assertIn("heldout_ll_after", result)
        self.assertTrue(result["outcome_by_action"])
        for bucket in result["outcome_by_action"].values():
            for key in ("n", "share", "brier", "ece", "ece_calibrated"):
                self.assertIn(key, bucket)
        diag = result["structural_diagnostics"]
        for key in ("plasticity_enabled", "diagnosis_triggers", "commits",
                    "rejections_by_reason", "residual_mean_recent50"):
            self.assertIn(key, diag)

    def test_detection_latency_step_aligned(self):
        # 干预步号稀疏（配速后）时仍能触发：旧下标口径此处永不触发
        pre = [(s, 0.1) for s in range(0, 80, 8)]
        post = [(84, 2.0), (92, 2.1), (100, 1.9), (108, 0.2)]
        latency, censored = _detection_latency_by_step(pre + post, 80)
        self.assertFalse(censored)
        self.assertEqual(latency, 4)
        latency, censored = _detection_latency_by_step(pre, 80)
        self.assertTrue(censored)

    def test_config_override_ablation_arm(self):
        cfg = replace(SYSTEMS["C"], coverage_exploration=False)
        result = run_experiment("C", master_seed=0, episodes_per_stage=1,
                                max_steps=60, config_override=cfg)
        self.assertIn("toggle_share", result["summary"]["intervene"])
        self.assertIn("exploration_efficiency_median",
                      result["summary"]["intervene"])


if __name__ == "__main__":
    unittest.main()
