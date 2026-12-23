"""WL Muse 实现级审查前三条修复的 stated case 测试。

1. 配对：环境种子与系统无关，八系统同题（规则集/布局/隐藏类别/同一步噪声）。
2. 变天：默认步数与协议 200 一致使变更可达；暴露率报告、指标只算暴露回合、
   提前终止单独报告。
3. 泄漏：step 返回智能体可见反馈不含规则触发；审计保留评估方字段；
   智能体/模块路径不读规则触发信息。
"""
import inspect
import json
import pathlib
import unittest

from tanjie.env import MAX_STEPS, GridWorldEnv, WorldObject, make_agent_interface
from tanjie.rules import Rule
from tanjie.runner import run_episode, run_experiment
from tanjie.systems import SYSTEMS, build_agent
from tanjie.types import Action


class TestPairingSeeds(unittest.TestCase):
    def test_eight_systems_same_episode_same_initial_state(self):
        """八系统同 master seed/stage/episode：种子清单与初始状态指纹一致。"""
        manifests, hashes = {}, {}
        for system in SYSTEMS:
            result = run_experiment(system, master_seed=7, episodes_per_stage=2,
                                    max_steps=5, pretrain_samples=0)
            manifests[system] = [(m["stage"], m["episode"], m["seed"])
                                 for m in result["seed_manifest"]]
            hashes[system] = {(stage, i): ep["initial_state_hash"]
                              for stage, eps in result["stage_results"].items()
                              for i, ep in enumerate(eps)}
        reference = next(iter(SYSTEMS))
        for system in SYSTEMS:
            self.assertEqual(manifests[system], manifests[reference], system)
            self.assertEqual(hashes[system], hashes[reference], system)

    def test_noise_same_step_regardless_of_actions(self):
        """噪声按 (环境种子, 步数) 派生：动作序列不同，同一步观测属性噪声一致。"""
        env_a = GridWorldEnv(stage="intervene")
        env_b = GridWorldEnv(stage="intervene")
        obs_a = env_a.reset(seed=123, rule_set_id="pair")
        obs_b = env_b.reset(seed=123, rule_set_id="pair")
        self.assertEqual([(o.id, o.color, o.shape) for o in obs_a.objects],
                         [(o.id, o.color, o.shape) for o in obs_b.objects])
        for step in range(10):
            obs_a, *_ = env_a.step(Action("observe"))
            target = obs_b.objects[step % len(obs_b.objects)]
            obs_b, *_ = env_b.step(Action("push", target.id, (1, 0)))
            self.assertEqual(
                [(o.id, o.color, o.shape) for o in obs_a.objects],
                [(o.id, o.color, o.shape) for o in obs_b.objects],
                f"step {step} 噪声不一致")


class TestShiftReachable(unittest.TestCase):
    def test_default_max_steps_matches_protocol(self):
        self.assertEqual(MAX_STEPS, 200)
        self.assertEqual(
            inspect.signature(run_experiment).parameters["max_steps"].default,
            MAX_STEPS)
        self.assertEqual(
            inspect.signature(run_episode).parameters["max_steps"].default,
            MAX_STEPS)

    def test_shift_actually_occurs_and_exposure_reported(self):
        """默认配置（不传 max_steps）变天关变更实际发生，暴露率字段存在。"""
        result = run_experiment("A", master_seed=0, episodes_per_stage=1)
        shift = result["summary"]["shift"]
        self.assertEqual(shift["shift_exposure_rate"], 1.0)
        self.assertEqual(shift["shift_exposed_episodes"], 1)
        self.assertEqual(shift["shift_unexposed_episodes"], 0)
        self.assertEqual(shift["brier_scope"], "shift_exposed_only")
        ep = result["stage_results"]["shift"][0]
        self.assertTrue(ep["shift_exposed"])
        self.assertIsNotNone(ep["shift_record"])
        self.assertTrue(80 <= ep["shift_scheduled_step"] <= 120)

    def test_unexposed_and_early_termination_reported_separately(self):
        """步数上限截断时未暴露单独计数；预算提前终止单独报告。"""
        result = run_experiment("A", master_seed=0, episodes_per_stage=1,
                                max_steps=10)
        shift = result["summary"]["shift"]
        self.assertEqual(shift["shift_exposure_rate"], 0.0)
        self.assertEqual(shift["shift_unexposed_due_step_cap"], 1)
        self.assertIn("early_terminated_episodes", shift)
        ep = result["stage_results"]["shift"][0]
        self.assertFalse(ep["shift_exposed"])
        self.assertFalse(ep["terminated_early"])  # 步数上限截断 != 提前终止


class TestNoRuleFiringLeak(unittest.TestCase):
    def _env_with_firing_rule(self):
        env = GridWorldEnv()
        env.reset(seed=1, rule_set_id="leak",
                  rule_set=[Rule("R1-0", "R1", predicate={"color": 0},
                                 params={"k": 2})],
                  objects=[WorldObject(0, 5, 5, 0, 0, 1, 0),
                           WorldObject(1, 1, 1, 1, 1, 1, 1)])
        return env

    def test_step_feedback_has_no_rule_info_but_audit_retains_it(self):
        env = self._env_with_firing_rule()
        obs, cost, done, feedback = env.step(Action("push", 0, (1, 0)))
        # 评估方审计仍记录触发（规则确实触发，stated case 成立）
        self.assertIn("R1", env.audit_log[-1].rule_firings)
        # 智能体可见反馈无规则触发/身份字段
        self.assertFalse(hasattr(feedback, "rule_firings"))
        self.assertFalse(hasattr(feedback, "truncated_chain"))
        dumped = json.dumps(feedback.to_dict())
        self.assertNotIn("rule_firings", dumped)
        self.assertNotIn("R1", dumped)
        self.assertNotIn("rule", json.dumps(obs.to_dict()))

    def test_agent_memory_and_record_have_no_rule_info(self):
        env = self._env_with_firing_rule()
        agent = build_agent("C", seed=0)
        obs = env.reset(seed=1, rule_set_id="leak2",
                        rule_set=[Rule("R1-0", "R1", predicate={"color": 0},
                                       params={"k": 2})],
                        objects=[WorldObject(0, 5, 5, 0, 0, 1, 0),
                                 WorldObject(1, 1, 1, 1, 1, 1, 1)])
        for _ in range(3):
            obs, record = agent.act(make_agent_interface(env), obs, "intervene")
            self.assertNotIn("rule_firings", json.dumps(record, default=str))
        agent.semantic.consolidate(agent.episodic)
        memory_dump = json.dumps(
            {"episodic": agent.episodic.events,
             "semantic": agent.semantic.outcome_summary}, default=str)
        self.assertNotIn("rule_firings", memory_dump)
        for rule_id in ("R1", "R2", "R3", "R4", "R5", "R6", "R7"):
            self.assertNotIn(f'"{rule_id}"', memory_dump)

    def test_agent_and_module_sources_do_not_read_rule_firings(self):
        """泄漏路径已断：智能体/模块源码不引用评估方字段。"""
        root = pathlib.Path(__file__).resolve().parent.parent / "tanjie"
        for name in ("agent.py", "modules.py"):
            source = (root / name).read_text(encoding="utf-8")
            self.assertNotIn("rule_firings", source, name)
            self.assertNotIn("audit_log", source, name)


if __name__ == "__main__":
    unittest.main()
