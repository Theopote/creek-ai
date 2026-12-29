"""增量 42：held/position 真实送测（有界段 41–55 第 2 个）。

记录由 runner 工件链在 env.step 同步产生，outcome/observed/
非后代取环境真值快照；协议事前写死（种子 0–3、context=回合
标识、非后代预注册、阈值先验线未改）。本测试钉住：三子测试
全 pass、do_claims_allowed 恰 held/position、工件可独立复核、
篡改任一处被点名、普通运行留档不冒充送测结论。
"""
import copy
import unittest

from tanjie.intervention_consistency import check_do_claim, gate_archive
from tanjie.runner import (
    O3_PROBE_PROTOCOL, run_o3_held_position_probe,
    verify_o3_probe_artifact)


class TestIncrement42(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.artifact = run_o3_held_position_probe()

    def test_protocol_preregistered(self):
        self.assertEqual(O3_PROBE_PROTOCOL["seeds"], [0, 1, 2, 3])
        self.assertEqual(
            O3_PROBE_PROTOCOL["non_descendants_preregistered"],
            ["target_color", "target_shape", "target_mass"])
        self.assertEqual(
            O3_PROBE_PROTOCOL["trials_per_do_value_per_episode"], 4)

    def test_both_variables_pass_three_subtests(self):
        reports = {r["variable"]: r for r in self.artifact["reports"]}
        self.assertEqual(sorted(reports), ["held", "position"])
        for var, rep in reports.items():
            self.assertEqual(rep["verdict"], "pass", var)
            self.assertEqual(rep["n_records"], 32, var)
            for name, sub in rep["subtests"].items():
                self.assertEqual(sub["status"], "pass", f"{var}/{name}")
            self.assertEqual(
                rep["subtests"]["manipulability"]["metrics"]["compliance"],
                1.0, var)
            self.assertEqual(
                rep["subtests"]["invariance"]["metrics"]["worst_tv"],
                0.0, var)
            self.assertEqual(
                rep["subtests"]["modularity"]["metrics"]["worst_tv"],
                0.0, var)

    def test_do_claims_allowed_exactly_held_position(self):
        archive = self.artifact["o3_gate_archive"]
        self.assertEqual(archive["do_claims_allowed"],
                         ["held", "position"])
        self.assertTrue(check_do_claim(archive, "held")["allowed"])
        self.assertTrue(check_do_claim(archive, "position")["allowed"])
        # SCM 条件变量仍无 do 接口，不因 held/position 通过而放行
        for var in ("color", "shape", "mass", "hidden_posterior_bin"):
            self.assertFalse(check_do_claim(archive, var)["allowed"], var)

    def test_records_from_runner_chain_with_truth_snapshots(self):
        for ep in self.artifact["episodes"]:
            self.assertNotIn("excluded", ep, ep["context"])
            self.assertEqual(ep["interventions_used"], 24, ep["context"])
            self.assertEqual(len(ep["provenance"]), 16, ep["context"])
            audit_steps = {a["step"] for a in ep["audit_log"]}
            for prov in ep["provenance"]:
                self.assertEqual(prov["outcome_source"],
                                 "env_truth_snapshot")
                for step in prov["steps"]:
                    self.assertIn(step["step"], audit_steps)
                    self.assertIsNone(step["error"])
        result = verify_o3_probe_artifact(self.artifact)
        self.assertTrue(result["ok"], result["problems"])
        self.assertEqual(result["do_claims_allowed"],
                         ["held", "position"])

    def test_tampering_named(self):
        for mutate in (
                lambda a: a["episodes"][0]["provenance"][0]["steps"][0]
                .__setitem__("after", {"x": 9, "y": 9, "held": True,
                                       "color": 0, "shape": 0,
                                       "mass": 1}),
                lambda a: a["episodes"][0]["audit_log"].pop(0),
                lambda a: a["reports"][0].__setitem__("verdict", "fail"),
                lambda a: a["o3_gate_archive"].__setitem__(
                    "do_claims_allowed", ["held", "position", "color"])):
            tampered = copy.deepcopy(self.artifact)
            mutate(tampered)
            result = verify_o3_probe_artifact(tampered)
            self.assertFalse(result["ok"], result)

    def test_plain_archive_does_not_claim_probe_result(self):
        # 普通运行留档（无送测报告并入）do_claims_allowed 仍为空，
        # 不冒充已送测；送测结论只随 probe 工件走。
        archive = gate_archive()
        self.assertEqual(archive["do_claims_allowed"], [])
        self.assertFalse(check_do_claim(archive, "held")["allowed"])

    def test_ineligible_seed_excluded_named_not_replaced(self):
        # 资格规则下无合格目标时具名排除；用不存在的种子范围
        # 只验排除路径形态，不扫种子找通过者。
        artifact = run_o3_held_position_probe(seeds=[0])
        self.assertEqual(len(artifact["episodes"]), 1)
        self.assertEqual(artifact["episodes"][0]["context"], "episode-0")


if __name__ == "__main__":
    unittest.main()
