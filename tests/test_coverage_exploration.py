"""增量 7 stated case：覆盖驱动探索（ntps-proto M5）与
诊断嵌套零模型/失配警告（M6b/M6c）。见 docs/inspiration-ntps.md。
"""
import dataclasses
import json
import math
import pathlib
import unittest

from tanjie.agent import SystemConfig, TanjieAgent
from tanjie.env import AgentInterface, GridWorldEnv, make_agent_interface
from tanjie.modules import (ActiveIntervention, CoverageTracker,
                            IntrinsicMotivation, StructuralCausalModel,
                            StructuralPlasticity, UncertaintyEstimator)
from tanjie.types import (Action, AttributionDiagnosis, InterventionProposal,
                          Observation, ObjectView, PredictionDistribution,
                          StepFeedback)


def _proposal(novelty, info=0.3, cost=3.0):
    return InterventionProposal(
        target_variable="position[obj0]",
        action=Action("push", 0, (1, 0)),
        predicted_distribution=PredictionDistribution(
            variable="displacement[obj0]",
            displacement_dist={"0": 0.5, "1": 0.5}),
        expected_cost=cost, expected_information_gain=info,
        expected_coverage_novelty=novelty)


class TestCoverageTracker(unittest.TestCase):
    def test_novelty_monotonic_decreasing_and_distinct_monotonic(self):
        tracker = CoverageTracker()
        key_a = CoverageTracker.coverage_key(0, 0, 1, Action("push", 0, (1, 0)))
        key_b = CoverageTracker.coverage_key(0, 0, 1, Action("push", 0, (0, 1)))
        self.assertEqual(tracker.novelty(key_a), 1.0)  # 未覆盖新颖度 1
        novelties = [tracker.novelty(key_a)]
        distinct = [tracker.distinct_covered]
        for _ in range(5):
            tracker.record(key_a)
            novelties.append(tracker.novelty(key_a))
            distinct.append(tracker.distinct_covered)
        # 同键新颖度严格单调递减，且等于 1/sqrt(1+count)
        self.assertTrue(all(x > y for x, y in zip(novelties, novelties[1:])))
        self.assertAlmostEqual(tracker.novelty(key_a), 1.0 / math.sqrt(6))
        # distinct 只增不减；重复登记同键不增加 distinct
        self.assertTrue(all(x <= y for x, y in zip(distinct, distinct[1:])))
        self.assertEqual(tracker.distinct_covered, 1)
        tracker.record(key_b)
        # 增量 18：方向不进覆盖键（学习格对齐），同格异方向同键
        self.assertEqual(key_a, key_b)
        self.assertEqual(tracker.distinct_covered, 1)
        self.assertEqual(tracker.total_records, 6)
        # toggle 与 push 方向不同键；可见特征不同不同键
        self.assertNotEqual(
            key_a, CoverageTracker.coverage_key(0, 0, 1, Action("toggle", 0)))
        self.assertNotEqual(
            key_a, CoverageTracker.coverage_key(1, 0, 1, Action("push", 0, (1, 0))))


class TestCoverageSelectionBias(unittest.TestCase):
    def test_uncovered_preferred_at_equal_info_gain(self):
        """同信息增益同代价：覆盖项使选择偏向未覆盖候选。"""
        intrinsic = IntrinsicMotivation()  # 默认小权重 0.01（增量 18 降权）
        covered = _proposal(novelty=1.0 / math.sqrt(10))  # 已执行 9 次
        uncovered = _proposal(novelty=1.0)
        self.assertGreater(intrinsic.score(uncovered, margin=0.5),
                           intrinsic.score(covered, margin=0.5))
        picked = max([covered, uncovered],
                     key=lambda c: intrinsic.score(c, margin=0.5))
        self.assertIs(picked, uncovered)

    def test_coverage_weight_configurable_and_ablation_zero(self):
        covered = _proposal(novelty=0.1)
        uncovered = _proposal(novelty=1.0)
        # 消融：权重 0 时覆盖项不影响评分（两候选等分）
        ablated = IntrinsicMotivation(w_coverage=0.0)
        self.assertAlmostEqual(ablated.score(covered, 0.5),
                               ablated.score(uncovered, 0.5))
        # 权重可配：放大权重放大分差，方向不变
        strong = IntrinsicMotivation(w_coverage=1.0)
        weak = IntrinsicMotivation(w_coverage=0.1)
        gap_strong = strong.score(uncovered, 0.5) - strong.score(covered, 0.5)
        gap_weak = weak.score(uncovered, 0.5) - weak.score(covered, 0.5)
        self.assertAlmostEqual(gap_strong, 10 * gap_weak)
        # 默认小权重不压过信息增益主项：信息增益差 0.2 > 覆盖满格差
        high_info_covered = _proposal(novelty=0.0, info=0.5)
        low_info_uncovered = _proposal(novelty=1.0, info=0.3)
        self.assertGreater(weak.score(high_info_covered, 0.5),
                           weak.score(low_info_uncovered, 0.5))

    def test_candidates_fill_novelty_only_with_tracker(self):
        obs = Observation(timestamp=0, step=0, energy_remaining=1000.0,
                          objects=[ObjectView(id=0, x=5, y=5, color=0,
                                              shape=0, mass=1)])
        scm, unc = StructuralCausalModel(), UncertaintyEstimator()
        tracker = CoverageTracker()
        # 预登记 push 3 次：同学习格各方向新颖度均为 1/sqrt(4)=0.5
        # （增量 18 键对齐学习格，方向不制造新颖度）
        east = CoverageTracker.coverage_key(0, 0, 1, Action("push", 0, (1, 0)))
        for _ in range(3):
            tracker.record(east)
        cands = ActiveIntervention().candidates(obs, scm, unc, coverage=tracker)
        by_dir = {c.action.direction: c for c in cands
                  if c.action.type == "push"}
        self.assertAlmostEqual(by_dir[(1, 0)].expected_coverage_novelty, 0.5)
        self.assertEqual(by_dir[(1, 0)].coverage_key, east)
        self.assertAlmostEqual(by_dir[(0, 1)].expected_coverage_novelty, 0.5)
        # 消融路径（coverage=None）：新颖度恒 0、无覆盖键
        cands_off = ActiveIntervention().candidates(obs, scm, unc)
        self.assertTrue(all(c.expected_coverage_novelty == 0.0
                            and c.coverage_key is None for c in cands_off))


class TestCoverageAgentWiring(unittest.TestCase):
    def _run_steps(self, config, steps=40):
        agent = TanjieAgent(config, seed=0)
        env = GridWorldEnv()
        obs = env.reset(seed=7, rule_set_id="coverage-test")
        interface = make_agent_interface(env)
        agent.begin_episode("intervene")
        records, distinct_trace = [], []
        for _ in range(steps):
            obs, record = agent.act(interface, obs, "intervene")
            records.append(record)
            distinct_trace.append(agent.coverage.distinct_covered)
            if record.get("done"):
                break
        return agent, records, distinct_trace

    def test_agent_records_coverage_monotonic(self):
        # 增量 19 起覆盖默认关，此处显式开启消融臂验证通路保留
        agent, records, distinct_trace = self._run_steps(
            SystemConfig(name="C-with-coverage",
                         coverage_exploration=True))
        self.assertTrue(agent.coverage.enabled)
        self.assertGreater(agent.coverage.total_records, 0)
        # distinct 覆盖单调不减
        self.assertTrue(all(x <= y for x, y in
                            zip(distinct_trace, distinct_trace[1:])))
        cov_records = [r["coverage"] for r in records if "coverage" in r]
        self.assertEqual(len(cov_records), agent.coverage.total_records)
        for cov in cov_records:
            self.assertGreater(cov["novelty_before"], 0.0)
            self.assertLessEqual(cov["novelty_before"], 1.0)
            self.assertGreaterEqual(cov["count_after"], 1)

    def test_ablation_switch_disables_coverage(self):
        agent, records, _ = self._run_steps(SystemConfig(
            name="C-no-coverage", coverage_exploration=False))
        self.assertFalse(agent.coverage.enabled)
        self.assertEqual(agent.intrinsic.w_coverage, 0.0)
        self.assertEqual(agent.coverage.total_records, 0)
        self.assertTrue(all("coverage" not in r for r in records))


class TestDiagnosisMismatchWarning(unittest.TestCase):
    def test_diagnose_carries_nested_null_state_and_warning(self):
        scm = StructuralCausalModel()
        for _ in range(StructuralPlasticity.PERSISTENCE):
            scm.record_residual(2.0, "intervention")
        diagnosis = StructuralPlasticity().diagnose(scm, step=50)
        self.assertIsNotNone(diagnosis)
        self.assertEqual(diagnosis.nested_null_check,
                         "not_implemented_heuristic_only")
        self.assertIsNotNone(diagnosis.mismatch_warning)
        self.assertIn("嵌套零模型", diagnosis.mismatch_warning)
        self.assertIn("失配", diagnosis.mismatch_warning)

    def test_sandbox_result_names_nested_null_and_warning(self):
        events = [{"color": 0, "shape": 0, "mass": mass,
                   "outcome": outcome, "action": {"type": "push"},
                   "evidence_source": "intervention"}
                  for mass, outcome in [(1, "1"), (3, "2")] * 30]
        diagnosis = AttributionDiagnosis(
            residual_id="r-test", candidate_causes={"missing_variable": 1.0},
            conclusion="missing_variable", timestamp=100)
        proposal = StructuralPlasticity().propose_and_validate(
            StructuralCausalModel(), diagnosis, events)
        result = proposal.sandbox_validation_result
        # 判定口径不变：passed 仍只由留出改善边际决定
        self.assertTrue(result["passed"], result)
        self.assertEqual(result["nested_null_model"],
                         "marginal_count_baseline")
        self.assertEqual(result["nested_null_log_loss"],
                         result["baseline_log_loss"])
        self.assertIn("失配", result["mismatch_warning"])


class TestDiagnosisFieldsNotAgentVisible(unittest.TestCase):
    """增量 8 防泄漏：诊断 mismatch_warning/nested_null_* 是智能体
    内部模块输出与评估方留档字段，不得出现在环境给智能体的
    Observation/StepFeedback/窄接口中（否则成环境真值泄漏通道）。"""

    FIELDS = ("mismatch_warning", "nested_null_check",
              "nested_null_model", "nested_null_log_loss")

    def test_observation_and_feedback_have_no_diagnosis_fields(self):
        for cls in (Observation, StepFeedback, ObjectView):
            names = {f.name for f in dataclasses.fields(cls)}
            for field in self.FIELDS:
                self.assertNotIn(field, names, f"{cls.__name__}.{field}")

    def test_env_outputs_and_interface_carry_no_diagnosis_fields(self):
        env = GridWorldEnv()
        obs = env.reset(seed=3, rule_set_id="diag-leak")
        interface = make_agent_interface(env)
        for field in self.FIELDS:
            self.assertFalse(hasattr(interface, field), field)
        self.assertEqual(
            {n for n in dir(AgentInterface) if not n.startswith("_")},
            {"register_prediction", "step", "charge_energy",
             "interventions_used", "energy_remaining", "step_count", "done"})
        new_obs, _cost, _done, feedback = interface.step(Action("observe"))
        dumped = json.dumps({"obs": obs.to_dict(),
                             "new_obs": new_obs.to_dict(),
                             "feedback": feedback.to_dict()},
                            ensure_ascii=False)
        for field in self.FIELDS:
            self.assertNotIn(field, dumped)

    def test_env_source_does_not_produce_diagnosis_fields(self):
        source = (pathlib.Path(__file__).resolve().parent.parent
                  / "tanjie" / "env.py").read_text(encoding="utf-8")
        for field in self.FIELDS:
            self.assertNotIn(field, source, field)


if __name__ == "__main__":
    unittest.main()
