"""增量 9 stated case：隐藏类别后验推断（ntps-proto M6 剖面思想）。

合成联动场景：4 物体真值隐藏类 [0,0,1,1]（h=1 为锚点阳性类，
push 位移 2 格、h=0 为 1 格），联动按同隐藏类同步移动，颜色各异
以排除 color 联动解释。断言：后验集中到真值类、模式后验集中、
干预预测后验混合分化；无信号/仅联动时不虚假集中（标签对称）；
消融关闭恒均匀且预测退化边际口径；智能体回合重置与留档。

增量 10：枚举计算成本进常数表记账（按假设数收费、随物体数
指数增长、消融不收费、配置哈希变更）；防泄漏覆盖后验新路径
（证据仅自可见转移、StepFeedback 无后验真值、窄接口不可达
隐藏真值、源码不引用评估方字段）。
"""
import dataclasses
import json
import pathlib
import re
import unittest

from tanjie import costs
from tanjie.agent import SystemConfig, TanjieAgent
from tanjie.env import (AgentInterface, GridWorldEnv, WorldObject,
                        make_agent_interface)
from tanjie.modules import StructuralCausalModel
from tanjie.rules import Rule
from tanjie.systems import build_agent
from tanjie.types import Action, ObjectView, Observation, StepFeedback

TRUE_H = {0: 0, 1: 0, 2: 1, 3: 1}
COLORS = {0: 0, 1: 1, 2: 2, 3: 3}  # 颜色各异，排除 color 联动解释


def linkage_obs(target, moved_rule):
    return [{"obj_id": o, "color": COLORS[o],
             "moved": moved_rule(o, target), "censored": False}
            for o in range(4) if o != target]


def train_synthetic(scm, cycles=6):
    """同可见特征（color/shape/mass 相同）下按真值类生成转移。"""
    for _ in range(cycles):
        for t in range(4):
            scm.update_from_transition(
                0, 0, 2 if TRUE_H[t] else 1, True, mass=1, obj_id=t,
                linkage_observations=linkage_obs(
                    t, lambda o, t: TRUE_H[o] == TRUE_H[t]))


class TestHiddenPosteriorConcentration(unittest.TestCase):
    def test_synthetic_linkage_posterior_concentrates_on_truth(self):
        scm = StructuralCausalModel()
        train_synthetic(scm)
        for oid, truth in TRUE_H.items():
            marginal = scm.hidden_marginal(oid)
            self.assertGreater(marginal[truth], 0.9,
                               f"obj{oid} 后验未集中到真值类 {truth}: {marginal}")
        self.assertGreater(scm.linkage_mode_posterior()["hidden"], 0.9)
        self.assertGreater(scm.anchor_mode_posterior()["h1_fast"], 0.9)
        self.assertGreater(scm.same_hidden_probability(0, 1), 0.9)
        self.assertLess(scm.same_hidden_probability(0, 2), 0.1)

    def test_prediction_mixture_separates_hidden_classes(self):
        scm = StructuralCausalModel()
        train_synthetic(scm)
        pred_fast = scm.predict_displacement(0, 0, 1, obj_id=2)   # 真值 h=1
        pred_slow = scm.predict_displacement(0, 0, 1, obj_id=0)   # 真值 h=0
        self.assertGreater(pred_fast["2"], pred_fast["1"])
        self.assertGreater(pred_slow["1"], pred_slow["2"])
        # 边际（无 obj_id）为两类混合，介于两者之间
        pred_marginal = scm.predict_displacement(0, 0, 1)
        self.assertLess(pred_slow["2"], pred_marginal["2"])
        self.assertLess(pred_marginal["2"], pred_fast["2"])
        for dist in (pred_fast, pred_slow, pred_marginal):
            self.assertAlmostEqual(sum(dist.values()), 1.0, places=9)


class TestNoFalseConcentration(unittest.TestCase):
    def test_no_signal_keeps_uniform_prior(self):
        scm = StructuralCausalModel()
        for t in range(4):
            scm.update_hidden_posterior(
                t, COLORS[t], displacement=None,
                linkage_observations=[{**o, "censored": True}
                                      for o in linkage_obs(t, lambda o, t: True)])
        for oid in range(4):
            self.assertEqual(scm.hidden_marginal(oid), (0.5, 0.5))
        self.assertEqual(scm.hidden_observation_count, 0)

    def test_linkage_only_learns_partition_not_labels(self):
        """仅联动证据：相对划分可定，绝对标签对称、边际不虚假集中。"""
        scm = StructuralCausalModel()
        for _ in range(6):
            for t in range(4):
                scm.update_hidden_posterior(
                    t, COLORS[t], displacement=None,
                    linkage_observations=linkage_obs(
                        t, lambda o, t: TRUE_H[o] == TRUE_H[t]))
        self.assertGreater(scm.same_hidden_probability(0, 1), 0.9)
        self.assertLess(scm.same_hidden_probability(0, 2), 0.1)
        for oid in range(4):
            self.assertAlmostEqual(scm.hidden_marginal(oid)[1], 0.5, places=6)

    def test_no_linkage_no_anchor_no_false_concentration(self):
        """无联动、位移恒 1：none 模式上升，边际不集中。"""
        scm = StructuralCausalModel()
        for _ in range(4):
            for t in range(4):
                scm.update_hidden_posterior(
                    t, COLORS[t], displacement=1,
                    linkage_observations=linkage_obs(t, lambda o, t: False))
        self.assertLess(scm.linkage_mode_posterior()["hidden"], 0.1)
        self.assertGreater(scm.anchor_mode_posterior()["none"], 0.5)
        for oid in range(4):
            self.assertLess(max(scm.hidden_marginal(oid)), 0.65)


class TestAblationAndAgentIntegration(unittest.TestCase):
    def test_disabled_posterior_uniform_and_marginal_prediction(self):
        scm = StructuralCausalModel(hidden_posterior_enabled=False)
        train_synthetic(scm)
        for oid in range(4):
            self.assertEqual(scm.hidden_marginal(oid), (0.5, 0.5))
        self.assertEqual(scm.predict_displacement(0, 0, 1, obj_id=2),
                         scm.predict_displacement(0, 0, 1))
        summary = scm.hidden_posterior_summary()
        self.assertFalse(summary["enabled"])

    def test_g_baseline_hidden_posterior_off_c_on(self):
        self.assertFalse(build_agent("G").scm.hidden_posterior_enabled)
        self.assertTrue(build_agent("C").scm.hidden_posterior_enabled)
        agent = TanjieAgent(SystemConfig(
            name="C-no-hidden", hidden_posterior=False))
        self.assertFalse(agent.scm.hidden_posterior_enabled)

    def test_agent_learns_posterior_and_resets_per_episode(self):
        """真实环境：R2 按 hidden 联动 + R1 hidden=1 位移 2 格。"""
        rules = [Rule("R2-0", "R2", {"attr": "any", "value": None},
                      {"link_by": "hidden"}),
                 Rule("R1-0", "R1", {"attr": "hidden", "value": 1},
                      {"k": 2})]
        objects = [WorldObject(id=i, x=1 + 2 * i, y=2 + 2 * i,
                               color=COLORS[i], shape=0, mass=1,
                               hidden=TRUE_H[i]) for i in range(4)]
        env = GridWorldEnv(stage="intervene")
        obs = env.reset(seed=7, rule_set=rules, objects=objects)
        agent = build_agent("C", seed=0)
        agent.begin_episode("intervene")
        interface = make_agent_interface(env)
        records = []
        for _ in range(30):
            obs, record = agent.act(interface, obs, "intervene")
            records.append(record)
            if record.get("done"):
                break
        summary = agent.scm.hidden_posterior_summary()
        self.assertGreater(summary["observation_count"], 0)
        self.assertTrue(any("hidden_posterior" in r for r in records))
        for marginal in summary["marginals"].values():
            self.assertAlmostEqual(sum(marginal), 1.0, places=9)
        # 回合重置：剖面回均匀，软计数保留
        soft_before = sum(sum(c.values()) for c in
                          agent.scm.hidden_displacement_counts.values())
        agent.begin_episode("intervene")
        self.assertEqual(agent.scm.hidden_marginal(0), (0.5, 0.5))
        self.assertEqual(agent.scm.hidden_observation_count, 0)
        soft_after = sum(sum(c.values()) for c in
                         agent.scm.hidden_displacement_counts.values())
        self.assertEqual(soft_before, soft_after)

    def test_rule_statement_hidden_only_when_posterior_strong(self):
        agent = build_agent("C", seed=0)
        self.assertNotIn("R2[hidden]", agent.rule_statement())
        train_synthetic(agent.scm)
        statement = agent.rule_statement()
        self.assertEqual(statement["R2[hidden]"]["link_by"], "hidden")
        self.assertGreater(statement["R2[hidden]"]["posterior"], 0.8)
        self.assertEqual(statement["R1[hidden=1]"]["k"], 2)


class TestHiddenEnumerationCostAccounting(unittest.TestCase):
    """增量 10：枚举成本进常数表，按实际假设数记账。"""

    PER = "hidden_posterior_per_hypothesis"

    def test_constant_registered_and_config_hash_updated(self):
        self.assertIn(self.PER, costs.COMPUTE_ENERGY_COSTS)
        self.assertGreater(costs.compute_cost(self.PER, 1536), 0.0)
        # 新表哈希不同于协议 v1.2 冻结文本所载旧表哈希，
        # 变更明示、须协议修订整表重新冻结（costs.py docstring）
        self.assertNotEqual(
            costs.compute_cost_config_hash(),
            "249ba2ceea2df97e8fde86ec26017dbd621aae9e2f04253bb5ec527a5e3af23a")
        self.assertEqual(costs.compute_cost_config_hash(),
                         costs.compute_cost_config_hash())

    def test_register_update_and_query_charge_by_hypothesis_count(self):
        scm = StructuralCausalModel()
        base = scm.compute_energy
        scm.register_hidden_objects([0, 1, 2, 3])
        # 扩增序列假设数 12+24+48+96=180
        self.assertAlmostEqual(
            scm.compute_energy - base,
            costs.compute_cost(self.PER, 12 + 24 + 48 + 96), places=12)
        mark = scm.compute_energy
        scm.update_hidden_posterior(
            0, COLORS[0], displacement=1,
            linkage_observations=linkage_obs(0, lambda o, t: False))
        # 更新扫描 96 假设 + 摘要权重扫描 96 假设
        self.assertAlmostEqual(scm.compute_energy - mark,
                               costs.compute_cost(self.PER, 192), places=12)
        mark = scm.compute_energy
        scm.hidden_marginal(0)
        self.assertAlmostEqual(scm.compute_energy - mark,
                               costs.compute_cost(self.PER, 96), places=12)
        # 已登记物体重复登记不扩增、不收费
        mark = scm.compute_energy
        scm.register_hidden_objects([0, 1])
        self.assertEqual(scm.compute_energy, mark)

    def test_enumeration_cost_scales_exponentially_with_objects(self):
        def update_cost(n):
            scm = StructuralCausalModel()
            scm.register_hidden_objects(list(range(n)))
            mark = scm.compute_energy
            scm.update_hidden_posterior(
                0, 0, displacement=1,
                linkage_observations=[
                    {"obj_id": o, "color": o % 4, "moved": False,
                     "censored": False} for o in range(1, n)])
            return scm.compute_energy - mark
        # 4→8 物体假设数 96→1536（16 倍），更新+摘要收费同倍
        self.assertAlmostEqual(update_cost(8) / update_cost(4), 16.0,
                               places=9)

    def test_disabled_posterior_charges_no_enumeration(self):
        scm = StructuralCausalModel(hidden_posterior_enabled=False)
        base = scm.compute_energy
        scm.register_hidden_objects([0, 1, 2, 3])
        scm.update_hidden_posterior(
            0, COLORS[0], displacement=2,
            linkage_observations=linkage_obs(0, lambda o, t: True))
        scm.hidden_marginal(0)
        scm.hidden_posterior_summary()
        self.assertEqual(scm.compute_energy, base)


class TestHiddenPosteriorNoLeakage(unittest.TestCase):
    """增量 10 防泄漏：后验新路径只吃可见转移、够不到隐藏真值。"""

    TRUTH_FIELDS = ("hidden", "hidden_category", "true_hidden",
                    "posterior", "marginal", "rule_firings")

    def test_visible_structures_have_no_hidden_truth_fields(self):
        for cls in (ObjectView, Observation, StepFeedback):
            names = {f.name for f in dataclasses.fields(cls)}
            for field in self.TRUTH_FIELDS:
                self.assertNotIn(field, names, f"{cls.__name__}.{field}")

    def test_step_feedback_and_interface_carry_no_posterior_truth(self):
        rules = [Rule("R2-0", "R2", {"attr": "any", "value": None},
                      {"link_by": "hidden"})]
        objects = [WorldObject(id=i, x=1 + 2 * i, y=2 + 2 * i,
                               color=COLORS[i], shape=0, mass=1,
                               hidden=TRUE_H[i]) for i in range(4)]
        env = GridWorldEnv(stage="intervene")
        obs = env.reset(seed=7, rule_set=rules, objects=objects)
        interface = make_agent_interface(env)
        self.assertEqual(
            {n for n in dir(AgentInterface) if not n.startswith("_")},
            {"register_prediction", "step", "charge_energy",
             "interventions_used", "energy_remaining", "step_count", "done"})
        for attr in ("hidden", "hidden_posterior", "rule_set",
                     "audit_log", "objects"):
            self.assertFalse(hasattr(interface, attr), attr)
        new_obs, _cost, _done, feedback = interface.step(
            Action("push", 0, (1, 0)))
        dumped = json.dumps({"obs": obs.to_dict(),
                             "new_obs": new_obs.to_dict(),
                             "feedback": feedback.to_dict()},
                            ensure_ascii=False)
        for field in self.TRUTH_FIELDS:
            self.assertNotIn(f'"{field}"', dumped, field)

    def test_posterior_evidence_only_from_visible_transitions(self):
        """同可见布局、隐藏真值互换、规则不引用 hidden 时，
        智能体后验轨迹须逐字相同——若证据偷读真值必然分叉。"""
        def run(hidden_map):
            rules = [Rule("R1-0", "R1", {"attr": "any", "value": None},
                          {"k": 1})]
            objects = [WorldObject(id=i, x=1 + 2 * i, y=2 + 2 * i,
                                   color=COLORS[i], shape=0, mass=1,
                                   hidden=hidden_map[i]) for i in range(4)]
            env = GridWorldEnv(stage="intervene")
            obs = env.reset(seed=11, rule_set=rules, objects=objects)
            agent = build_agent("C", seed=0)
            agent.begin_episode("intervene")
            interface = make_agent_interface(env)
            summaries = []
            for _ in range(20):
                obs, record = agent.act(interface, obs, "intervene")
                if "hidden_posterior" in record:
                    summaries.append(record["hidden_posterior"])
                if record.get("done"):
                    break
            return summaries, agent.rule_statement()
        summaries_a, statement_a = run(TRUE_H)
        summaries_b, statement_b = run({i: 1 - h for i, h in TRUE_H.items()})
        self.assertTrue(summaries_a)
        self.assertEqual(summaries_a, summaries_b)
        self.assertEqual(statement_a, statement_b)

    def test_agent_and_modules_source_do_not_read_truth(self):
        root = pathlib.Path(__file__).resolve().parent.parent / "tanjie"
        for name in ("agent.py", "modules.py"):
            source = (root / name).read_text(encoding="utf-8")
            self.assertNotIn("rule_firings", source, name)
            self.assertNotIn("audit_log", source, name)
            # 环境物体隐藏真值属性访问（.hidden 后非标识符字符），
            # 与智能体自身 hidden_* 后验状态区分
            self.assertIsNone(re.search(r"\.hidden(?![\w])", source), name)


if __name__ == "__main__":
    unittest.main()
