"""增量 45（有界段 5/15）：S10 诊断先行 + 重放登记 + O2 顺序。

S10（增量 35 定夺 (b) 降级标注 + (i) 只登记不提交）：
观察/预训练/未标注残差只登记、永不触发结构诊断；沙盒
改善证据只认 intervention 事件；观察维降级字段进 runner
留档与 decision 报告、不进六维判定。
Mlin 审查并入：run_id 全局唯一登记、整份重放重复提交拒绝；
O2 归因判定顺序与判别干预要求事前写死并机检（门序、
电池固定序、context provenance、归因不直接提交）。
"""
import copy
import tempfile
import unittest
from pathlib import Path

import decision
from tanjie.modules import StructuralCausalModel, StructuralPlasticity
from tanjie.residual_attribution import (
    BATTERY_ORDER, DECISION_ORDER, PROBES, SIGNATURES, ProbeRecord,
    design_battery, evaluate_attribution)
from tanjie.run_registry import (
    DuplicateSubmissionError, RegistryCorruptError, read_registry,
    register_submission)
from tanjie.runner import (
    run_experiment, run_o3_mass_probe, submit_probe_artifact)
from tanjie.types import AttributionDiagnosis


def _diagnosis():
    return AttributionDiagnosis(
        residual_id="r45", candidate_causes={"missing_variable": 1.0},
        conclusion="missing_variable", timestamp=0)


def _events(source, n=60):
    return [{"color": 0, "shape": 0, "mass": 1 if i % 2 == 0 else 3,
             "outcome": "1" if i % 2 == 0 else "2",
             "action": {"type": "push"}, "evidence_source": source}
            for i in range(n)]


class TestDiagnosisFirstResidualGate(unittest.TestCase):
    def test_observation_residuals_never_trigger(self):
        for source in ("observation", "pretrain", "unspecified"):
            scm = StructuralCausalModel()
            for _ in range(30):
                scm.record_residual(5.0, source)
            self.assertIsNone(
                StructuralPlasticity().diagnose(scm, step=10), source)
            self.assertEqual(
                scm.residual_counts_by_source()[source], 30)

    def test_untagged_direct_assignment_fail_closed(self):
        scm = StructuralCausalModel()
        scm.residual_history = [5.0] * 10  # 无来源登记
        self.assertIsNone(StructuralPlasticity().diagnose(scm, step=1))
        self.assertEqual(
            scm.residual_counts_by_source()["unspecified"], 10)

    def test_mixed_window_counts_only_intervention(self):
        scm = StructuralCausalModel()
        for _ in range(4):
            scm.record_residual(5.0, "intervention")
        for _ in range(20):
            scm.record_residual(5.0, "observation")
        # 干预残差不足 PERSISTENCE：观察残差不补位触发
        self.assertIsNone(StructuralPlasticity().diagnose(scm, step=1))
        scm.record_residual(5.0, "intervention")
        self.assertIsNotNone(
            StructuralPlasticity().diagnose(scm, step=1))

    def test_unknown_source_rejected_loudly(self):
        scm = StructuralCausalModel()
        with self.assertRaises(ValueError):
            scm.record_residual(1.0, "dream")
        with self.assertRaises(ValueError):
            scm.update_from_transition(
                0, 0, 1, False, residual_source="dream")

    def test_sandbox_excludes_non_intervention_events(self):
        for source in ("observation", "pretrain", "unspecified"):
            prop = StructuralPlasticity().propose_and_validate(
                StructuralCausalModel(), _diagnosis(), _events(source))
            result = prop.sandbox_validation_result
            self.assertFalse(result["passed"], source)
            self.assertEqual(result["reason"], "insufficient_data")
            self.assertEqual(
                result["excluded_non_intervention_events"], 60)
            self.assertEqual(result["excluded_by_source"], {source: 60})
        # 同数据标注 intervention 则照常可提交（门不误杀）
        prop = StructuralPlasticity().propose_and_validate(
            StructuralCausalModel(), _diagnosis(),
            _events("intervention"))
        self.assertTrue(prop.sandbox_validation_result["passed"],
                        prop.sandbox_validation_result)

    def test_observe_stage_downgraded_and_no_commit(self):
        result = run_experiment("C", master_seed=0,
                                episodes_per_stage=1, max_steps=30)
        entry = result["summary"]["observe"]
        dim = entry["observation_dimension"]
        self.assertEqual(dim["s10_status"], "downgraded_label_only")
        self.assertFalse(dim["learning_evidence"])
        self.assertFalse(dim["in_six_dimension_verdict"])
        self.assertEqual(dim["structural_commits_in_observe"], 0)
        diag = result["stage_results"]["intervene"][0][
            "structural_diagnostics"]
        self.assertEqual(diag["diagnosis_trigger_source"],
                         "intervention_only")
        self.assertIn("residual_counts_by_source", diag)
        self.assertEqual(
            diag["residual_counts_by_source"]["observation"], 0)

    def test_decision_report_observation_not_in_verdict(self):
        archives = {}
        for system in ("C", "G", "B-vis"):
            run = {"system": system, "master_seed": 0,
                   "stage_results": {
                       "observe": [{
                           "rule_statement_score": {"f1": 0.0},
                           "probe_brier": 0.26}],
                       "intervene": [{"brier": 0.1, "ece": 0.05,
                                      "energy_used": 10.0,
                                      "exploration_efficiency": 0.01}],
                       "transfer": [{"brier": 0.1}],
                       "shift": []}}
            archives[system] = {0: run, 1: copy.deepcopy(run)}
        verdict = decision.decide(archives)
        dim = verdict["observation_dimension"]
        self.assertFalse(dim["learning_evidence"])
        self.assertFalse(dim["in_six_dimension_verdict"])
        self.assertNotIn("observation", verdict["dimensions"])
        self.assertEqual(
            dim["per_system"]["C"]["rule_statement_f1_mean"], 0.0)


class TestRunRegistryReplayClosure(unittest.TestCase):
    def test_duplicate_run_id_and_digest_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            reg = Path(td) / "registry.jsonl"
            entry = register_submission(
                "run-1", "o3_mass_probe", "digest-a",
                registry_path=reg)
            self.assertEqual(entry["seq"], 0)
            with self.assertRaises(DuplicateSubmissionError):
                register_submission(
                    "run-1", "o3_mass_probe", "digest-b",
                    registry_path=reg)
            with self.assertRaises(DuplicateSubmissionError):
                # 换 run_id 整份重放同一工件
                register_submission(
                    "run-2", "o3_mass_probe", "digest-a",
                    registry_path=reg)
            register_submission("run-2", "o3_mass_probe", "digest-b",
                                registry_path=reg)
            entries = read_registry(reg)
            self.assertEqual([e["run_id"] for e in entries],
                             ["run-1", "run-2"])
            self.assertEqual(entries[1]["prev_entry_hash"],
                             entries[0]["entry_hash"])

    def test_tampered_registry_chain_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            reg = Path(td) / "registry.jsonl"
            register_submission("run-1", "x", "digest-a",
                                registry_path=reg)
            text = reg.read_text(encoding="utf-8").replace(
                "run-1", "run-9")
            reg.write_text(text, encoding="utf-8")
            with self.assertRaises(RegistryCorruptError):
                read_registry(reg)
            with self.assertRaises(RegistryCorruptError):
                register_submission("run-2", "x", "digest-b",
                                    registry_path=reg)

    def test_submit_artifact_twice_rejected(self):
        artifact = run_o3_mass_probe(run_id="inc45-mass")
        with tempfile.TemporaryDirectory() as td:
            reg = Path(td) / "registry.jsonl"
            first = submit_probe_artifact(artifact, registry_path=reg)
            self.assertTrue(first["ok"], first)
            self.assertTrue(first["registered"])
            with self.assertRaises(DuplicateSubmissionError):
                submit_probe_artifact(artifact, registry_path=reg)
            # 坏工件不登记、不占 run_id
            bad = copy.deepcopy(artifact)
            bad["run_id"] = "inc45-bad"
            result = submit_probe_artifact(bad, registry_path=reg)
            self.assertFalse(result["ok"])
            self.assertFalse(result["registered"])
            self.assertEqual(
                [e["run_id"] for e in read_registry(reg)],
                ["inc45-mass"])


class TestO2DecisionOrder(unittest.TestCase):
    def _modal(self, cause="missing_variable"):
        records = []
        for probe_id in BATTERY_ORDER:
            modal = max(SIGNATURES[cause][probe_id],
                        key=SIGNATURES[cause][probe_id].get)
            records += [ProbeRecord(probe_id, modal,
                                    context="episode-0")] * 4
        return records

    def test_order_and_requirements_preregistered(self):
        design = design_battery()
        self.assertEqual(design["decision_order"],
                         list(DECISION_ORDER))
        req = design["discriminating_intervention_requirements"]
        self.assertEqual(req["battery_order"], list(BATTERY_ORDER))
        self.assertEqual(req["gate_order"],
                         ["separation", "sample_and_budget",
                          "nested_null", "posterior_and_margin"])
        self.assertIn("intervention", req["trigger_source"])
        result = evaluate_attribution(self._modal())
        self.assertEqual(result["status"], "identified")
        self.assertEqual(result["gate_order"], req["gate_order"])

    def test_missing_context_undecided(self):
        records = [ProbeRecord(r.probe_id, r.outcome)
                   for r in self._modal()]
        result = evaluate_attribution(records)
        self.assertEqual(result["status"], "undecided")
        self.assertTrue(any("context" in x for x in result["reasons"]))

    def test_battery_order_violation_undecided(self):
        records = list(reversed(self._modal()))
        result = evaluate_attribution(records)
        self.assertEqual(result["status"], "undecided")
        self.assertTrue(any("执行序" in x for x in result["reasons"]))

    def test_gate_reasons_in_preregistered_order(self):
        # 混合证据同时触发零模型/后验门时，零模型原因在前
        records = []
        for probe_id in BATTERY_ORDER:
            outcomes = PROBES[probe_id]["outcomes"]
            records += [ProbeRecord(probe_id,
                                    outcomes[i % len(outcomes)],
                                    context="episode-0")
                        for i in range(4)]
        result = evaluate_attribution(records)
        self.assertEqual(result["status"], "undecided")
        joined = " | ".join(result["reasons"])
        if "嵌套零模型门" in joined and "后验门" in joined:
            self.assertLess(joined.index("嵌套零模型门"),
                            joined.index("后验门"))


if __name__ == "__main__":
    unittest.main()
