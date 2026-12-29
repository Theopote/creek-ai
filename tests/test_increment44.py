"""增量 44（有界段 4/15）：O2 残差归因定义 + 工件链绑定补述。

O2：四门（分离/样本+预算/后验/嵌套零模型）全过才
identified，否则 undecided；签名事前假设未校准，合成
stated case 只验判定机制。绑定（Mlin 审查并入）：probe
工件每条记录带 run_id+种子+回合标识，跨回合借记录与
工件内重放即使重算 artifact_digest 也具名拒绝；跨运行
重放无登记表，binding_status 明示未关。
"""
import copy
import unittest

from tanjie.residual_attribution import (
    PROBES, SIGNATURES, ProbeRecord, audit_current_diagnose,
    design_battery, evaluate_attribution, pairwise_separation)
from tanjie.runner import (
    run_o3_held_position_probe, run_o3_mass_probe,
    verify_o3_mass_probe_artifact, verify_o3_probe_artifact)
from tanjie.types import canonical_hash


def _modal_records(cause, per_probe=4):
    records = []
    for probe_id in PROBES:
        modal = max(SIGNATURES[cause][probe_id],
                    key=SIGNATURES[cause][probe_id].get)
        records += [ProbeRecord(probe_id, modal,
                                context="episode-0")] * per_probe
    return records


class TestO2Definition(unittest.TestCase):
    def test_battery_separates_all_cause_pairs_within_budget(self):
        design = design_battery()
        self.assertEqual(design["inseparable_pairs"], [])
        for pair, v in pairwise_separation().items():
            self.assertGreaterEqual(v["max_tv"], 0.50, pair)
        self.assertEqual(design["min_probes_total"], 16)
        self.assertEqual(design["min_energy_total"], 68.0)
        self.assertTrue(design["within_budget"])
        self.assertEqual(design["thresholds"]["status"],
                         "prior_not_calibrated")

    def test_clean_signature_identified_each_cause(self):
        for cause in SIGNATURES:
            result = evaluate_attribution(_modal_records(cause))
            self.assertEqual(result["status"], "identified", cause)
            self.assertEqual(result["conclusion"], cause)
            self.assertGreaterEqual(result["posterior"][cause], 0.80)
            self.assertEqual(
                result["calibration_status"],
                "signature_prior_not_calibrated")

    def test_insufficient_probes_undecided(self):
        result = evaluate_attribution(
            _modal_records("missing_variable", per_probe=2))
        self.assertEqual(result["status"], "undecided")
        self.assertEqual(result["conclusion"], "undecided")
        self.assertTrue(any("样本门" in r for r in result["reasons"]))

    def test_mixed_evidence_undecided_not_forced(self):
        records = []
        for probe_id in PROBES:
            outcomes = PROBES[probe_id]["outcomes"]
            records += [ProbeRecord(probe_id, outcomes[i % len(outcomes)])
                        for i in range(4)]
        result = evaluate_attribution(records)
        self.assertEqual(result["status"], "undecided")
        self.assertEqual(result["conclusion"], "undecided")
        self.assertTrue(result["reasons"])

    def test_over_budget_undecided(self):
        result = evaluate_attribution(
            _modal_records("rule_change", per_probe=8))
        self.assertEqual(result["status"], "undecided")
        self.assertTrue(any("预算门" in r for r in result["reasons"]))

    def test_unregistered_probe_or_outcome_rejected_loudly(self):
        with self.assertRaises(ValueError):
            evaluate_attribution([ProbeRecord("teleport", "stable")])
        with self.assertRaises(ValueError):
            evaluate_attribution(
                [ProbeRecord("repeat_observe", "exploded")])

    def test_current_diagnose_audit_undecided(self):
        audit = audit_current_diagnose()
        self.assertEqual(audit["status"], "undecided")
        self.assertFalse(audit["conclusion_allowed"])


class TestArtifactChainBinding(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.held = run_o3_held_position_probe(run_id="inc44-held")
        cls.mass = run_o3_mass_probe(run_id="inc44-mass")

    def test_every_record_bound_run_seed_episode(self):
        for artifact in (self.held, self.mass):
            self.assertTrue(artifact["run_id"])
            status = artifact["binding_status"]
            self.assertTrue(status["within_artifact_replay_closed"])
            self.assertTrue(status["cross_episode_borrowing_closed"])
            # 增量 45：提交登记表已实现，重复提交拒绝；
            # 无签名、首次伪造仍可入表，如实标注
            self.assertEqual(
                status["cross_run_replay_registry"],
                "implemented_submission_registry_duplicate_rejected")
            self.assertEqual(status["authenticity"],
                             "registry_uniqueness_only_no_secret")
            for ep in artifact["episodes"]:
                for prov in ep["provenance"]:
                    chain = prov["runner_chain"]
                    self.assertEqual(chain["run_id"],
                                     artifact["run_id"])
                    self.assertEqual(chain["episode_seed"], ep["seed"])
                    self.assertEqual(chain["episode_id"], ep["context"])
        self.assertTrue(verify_o3_probe_artifact(self.held)["ok"])
        self.assertTrue(verify_o3_mass_probe_artifact(self.mass)["ok"])

    def _redigest(self, artifact):
        artifact["artifact_digest"] = canonical_hash(
            {k: v for k, v in artifact.items()
             if k != "artifact_digest"})
        return artifact

    def test_cross_episode_borrowing_rejected_even_redigested(self):
        for artifact, verify in (
                (self.held, verify_o3_probe_artifact),
                (self.mass, verify_o3_mass_probe_artifact)):
            tampered = copy.deepcopy(artifact)
            # 把 episode-0 的一条记录借到 episode-1 顶替，
            # 并重算工件摘要——绑定核对仍须点名。
            borrowed = copy.deepcopy(
                tampered["episodes"][0]["provenance"][0])
            tampered["episodes"][1]["provenance"][0] = borrowed
            result = verify(self._redigest(tampered))
            self.assertFalse(result["ok"], result)
            self.assertTrue(any(
                "borrowing" in p or "runner_chain" in p
                or "mismatch" in p for p in result["problems"]),
                result["problems"])

    def test_within_artifact_replay_rejected_even_redigested(self):
        for artifact, verify in (
                (self.held, verify_o3_probe_artifact),
                (self.mass, verify_o3_mass_probe_artifact)):
            tampered = copy.deepcopy(artifact)
            # 同回合内复制一条 provenance 顶替另一条（步号重放）
            tampered["episodes"][0]["provenance"][1] = copy.deepcopy(
                tampered["episodes"][0]["provenance"][0])
            result = verify(self._redigest(tampered))
            self.assertFalse(result["ok"], result)
            self.assertTrue(any("replayed" in p or "mismatch" in p
                                for p in result["problems"]),
                            result["problems"])

    def test_report_record_not_in_provenance_rejected(self):
        tampered = copy.deepcopy(self.mass)
        tampered["reports"][0]["records"][0]["context"] = "episode-99"
        result = verify_o3_mass_probe_artifact(self._redigest(tampered))
        self.assertFalse(result["ok"], result)
        self.assertIn("reports_provenance_record_mismatch",
                      result["problems"])

    def test_missing_run_id_rejected(self):
        tampered = copy.deepcopy(self.held)
        del tampered["run_id"]
        result = verify_o3_probe_artifact(self._redigest(tampered))
        self.assertFalse(result["ok"], result)
        self.assertIn("run_id_missing", result["problems"])


if __name__ == "__main__":
    unittest.main()
