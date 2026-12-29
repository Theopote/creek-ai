"""增量 43：mass 真 do 接口（有界段 41–55 第 3 个）。

adjust_mass 加减负重只改质量档，规则引擎按新质量结算
（R4 区域总质量边沿、push/lift 代价）；送测协议事前写死
（种子 0–3、context=回合标识、outcome=lift 审计代价真值、
非后代预注册 color/shape/held/position、阈值先验线未改），
记录由 runner 工件链同步产生并带 runner_chain 绑定字段。
本测试钉住：只改质量档、非法档位拒绝且状态不变、R4 按新
质量结算、三子测试全 pass 才放行 mass、普通留档不冒充
通过、篡改任一处被点名。
"""
import copy
import unittest

from tanjie.env import GridWorldEnv, WorldObject
from tanjie.intervention_consistency import check_do_claim, gate_archive
from tanjie.rules import Rule
from tanjie.runner import (
    O3_MASS_PROBE_PROTOCOL, run_o3_mass_probe,
    verify_o3_mass_probe_artifact)
from tanjie.types import Action


def _env(objects, rules):
    env = GridWorldEnv(stage="intervene")
    env.reset(seed=0, rule_set_id="inc43", rule_set=rules,
              objects=objects)
    return env


class TestAdjustMassInterface(unittest.TestCase):
    def test_only_mass_tier_changes(self):
        env = _env([WorldObject(0, 0, 9, 1, 2, 1, 1)], [])
        _, cost, _, fb = env.step(
            Action("adjust_mass", obj_id=0, mass_value=3))
        o = env.objects[0]
        self.assertIsNone(fb.error)
        self.assertEqual((o.x, o.y, o.color, o.shape, o.mass,
                          o.hidden, o.held),
                         (0, 9, 1, 2, 3, 1, False))
        self.assertEqual(cost, 4.0)  # 基础价 2 + 档变化 2
        self.assertEqual(env.interventions_used, 1)

    def test_invalid_mass_value_rejected_state_unchanged(self):
        for bad in (None, 0, 4, True, "3"):
            env = _env([WorldObject(0, 0, 9, 1, 2, 2, 0)], [])
            _, cost, _, fb = env.step(
                Action("adjust_mass", obj_id=0, mass_value=bad))
            self.assertIsNotNone(fb.error, bad)
            self.assertEqual(env.objects[0].mass, 2, bad)
            self.assertEqual(cost, 1.0, bad)

    def test_r4_settles_by_new_mass(self):
        # 左区总质量 1+1=2 < theta 4；target 加负重到 3 后
        # 总质量 5 >= 4 边沿触发，effect_color 物体右移；
        # 减回 1 后总质量 3 < 4 解除，再加到 3 再次触发。
        rules = [Rule("R4-0", "R4",
                      {"attr": "any", "value": None},
                      {"theta": 4, "zone": "left",
                       "effect_color": 2, "effect_dx": 1})]
        env = _env([WorldObject(0, 0, 9, 0, 0, 1, 0),
                    WorldObject(1, 1, 9, 2, 0, 1, 0)], rules)
        env.step(Action("adjust_mass", obj_id=0, mass_value=3))
        self.assertEqual(env.objects[1].x, 2)
        self.assertIn("R4", env.audit_log[-1].rule_firings)
        env.step(Action("adjust_mass", obj_id=0, mass_value=1))
        self.assertEqual(env.objects[1].x, 2)
        env.step(Action("adjust_mass", obj_id=0, mass_value=3))
        self.assertEqual(env.objects[1].x, 3)

    def test_push_lift_cost_by_new_mass(self):
        env = _env([WorldObject(0, 0, 9, 0, 0, 1, 0)], [])
        env.step(Action("adjust_mass", obj_id=0, mass_value=3))
        _, lift_cost, _, _ = env.step(Action("lift", obj_id=0))
        self.assertEqual(lift_cost, 6.0)  # 3 + 新质量 3
        env.step(Action("drop", obj_id=0, cell=(0, 9)))
        _, push_cost, _, _ = env.step(
            Action("push", obj_id=0, direction=(1, 0)))
        self.assertEqual(push_cost, 5.0)  # 2 + 新质量 3


class TestMassProbe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.artifact = run_o3_mass_probe()

    def test_protocol_preregistered(self):
        self.assertEqual(O3_MASS_PROBE_PROTOCOL["seeds"], [0, 1, 2, 3])
        self.assertEqual(O3_MASS_PROBE_PROTOCOL["do_values"], [3, 1])
        self.assertEqual(
            O3_MASS_PROBE_PROTOCOL["non_descendants_preregistered"],
            ["target_color", "target_shape", "target_held",
             "target_position"])
        self.assertEqual(
            O3_MASS_PROBE_PROTOCOL["trials_per_do_value_per_episode"],
            4)

    def test_mass_passes_three_subtests_and_is_allowed(self):
        report = self.artifact["reports"][0]
        self.assertEqual(report["variable"], "mass")
        self.assertEqual(report["verdict"], "pass")
        self.assertEqual(report["n_records"], 32)
        for name, sub in report["subtests"].items():
            self.assertEqual(sub["status"], "pass", name)
        self.assertEqual(
            report["subtests"]["manipulability"]["metrics"]
            ["compliance"], 1.0)
        archive = self.artifact["o3_gate_archive"]
        self.assertEqual(archive["do_claims_allowed"], ["mass"])
        self.assertTrue(check_do_claim(archive, "mass")["allowed"])
        # 其余条件变量仍无 do 接口，不因 mass 通过而放行
        for var in ("color", "shape", "hidden_posterior_bin"):
            self.assertFalse(check_do_claim(archive, var)["allowed"],
                             var)

    def test_records_bound_to_runner_chain(self):
        for ep in self.artifact["episodes"]:
            self.assertNotIn("excluded", ep, ep["context"])
            self.assertEqual(ep["interventions_used"], 24,
                             ep["context"])
            self.assertEqual(len(ep["provenance"]), 8, ep["context"])
            for prov in ep["provenance"]:
                chain = prov["runner_chain"]
                self.assertEqual(chain["artifact"], "o3_mass_probe")
                self.assertEqual(
                    chain["protocol_id"], "o3-mass-probe-v1")
                self.assertEqual(chain["protocol_hash"],
                                 self.artifact["protocol_hash"])
                self.assertEqual(chain["episode_seed"], ep["seed"])
                self.assertEqual(chain["initial_state_hash"],
                                 ep["initial_state_hash"])
                self.assertEqual(
                    chain["audit_steps"],
                    [s["step"] for s in prov["steps"]])
                self.assertEqual(len(chain["record_digest"]), 64)
                for step in prov["steps"]:
                    self.assertIsNone(step["error"])
        result = verify_o3_mass_probe_artifact(self.artifact)
        self.assertTrue(result["ok"], result["problems"])
        self.assertEqual(result["do_claims_allowed"], ["mass"])

    def test_tampering_named(self):
        for mutate in (
                lambda a: a["episodes"][0]["provenance"][0]
                ["runner_chain"].__setitem__("episode_seed", 99),
                lambda a: a["episodes"][0]["provenance"][0]["steps"][0]
                ["after"].__setitem__("mass", 2),
                lambda a: a["episodes"][0]["audit_log"].pop(0),
                lambda a: a["reports"][0].__setitem__("verdict", "fail"),
                lambda a: a["o3_gate_archive"].__setitem__(
                    "do_claims_allowed", ["mass", "color"])):
            tampered = copy.deepcopy(self.artifact)
            mutate(tampered)
            result = verify_o3_mass_probe_artifact(tampered)
            self.assertFalse(result["ok"], result)

    def test_plain_archive_does_not_claim_probe_result(self):
        # 普通运行留档（无送测报告并入）mass 不放行，不冒充
        # 已送测；放行只随 probe 工件的报告走。
        archive = gate_archive()
        self.assertEqual(archive["do_claims_allowed"], [])
        self.assertFalse(check_do_claim(archive, "mass")["allowed"])


if __name__ == "__main__":
    unittest.main()
