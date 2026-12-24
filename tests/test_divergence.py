"""增量 19：Pareto/标量分叉诊断 stated case。

钉住：反事实复算三类归因（agree / scalar_winner_dominated /
front_preference_override）、复算与账本 selected_index 一致性
哨兵、配对轨迹首分叉与分叉前口径、runner 默认不留步记录。
合成账本数值只验分类逻辑，非框架证据。
"""
import dataclasses
import unittest

from tanjie.agent import TanjieAgent
from tanjie.divergence import (analyze_records, compare_paired,
                               counterfactual, scalar_score)
from tanjie.runner import derive_seed, run_episode
from tanjie.systems import SYSTEMS

WEIGHTS = {"w_info": 1.0, "w_coverage": 0.01,
           "w_homeostasis": 0.1, "w_cost": 0.01}


def _entry(index, ig, novelty, benefit, cost, action="push",
           feasible=True):
    return {"index": index, "action": {"type": action},
            "objectives": {"information_gain": ig,
                           "coverage_novelty": novelty,
                           "homeostatic_benefit": benefit,
                           "cost": cost},
            "feasible": feasible, "infeasible_reason": None,
            "pareto_rank": None, "dominated_by_count": None,
            "front_preference": None, "scalar_score": None}


def _arbitration(ledger, selected, mode="pareto", amplitude=1.0):
    return {"mode": mode, "reason": "selected", "margin": 0.5,
            "exploration_amplitude": amplitude,
            "parameters": {"scalar_weights": dict(WEIGHTS)},
            "front_sizes": [], "selected_index": selected,
            "ledger": ledger}


class CounterfactualClassificationTest(unittest.TestCase):
    def test_agree(self):
        ledger = [_entry(0, 0.30, 1.0, 0.01, 3.0),
                  _entry(1, 0.10, 0.5, 0.0, 5.0)]
        row = counterfactual(_arbitration(ledger, 0))
        self.assertEqual(row["cause"], "agree")
        self.assertFalse(row["recompute_mismatch"])

    def test_scalar_winner_dominated_only_via_benefit_tie(self):
        # 支配者四维不劣（含代价更低），标量分必然不劣——故
        # scalar_winner_dominated 在现行权重符号下结构性不可能：
        # 标量分是四维的单调函数（IG/新颖度正、代价负；稳态
        # 收益不进标量分）。唯一通道：支配仅靠稳态收益严格更优
        # 且其余全等时标量并列、输入序决胜选了被支配者。
        ledger = [_entry(0, 0.30, 0.5, 0.0, 3.0),
                  _entry(1, 0.30, 0.5, 0.01, 3.0)]  # 1 支配 0
        row = counterfactual(_arbitration(ledger, 1))
        self.assertEqual(row["cause"], "scalar_winner_dominated")
        self.assertEqual(row["scalar_winner_index"], 0)
        self.assertEqual(row["pareto_winner_index"], 1)

    def test_front_preference_override(self):
        # 两候选互不支配（IG 高者代价高）；幅度 0 时偏好只看
        # 稳态收益-代价，选低 IG 者；标量选高 IG 者。
        ledger = [_entry(0, 0.30, 0.5, 0.0, 5.0),
                  _entry(1, 0.10, 0.5, 0.02, 2.0)]
        row = counterfactual(
            _arbitration(ledger, 1, amplitude=0.0))
        self.assertEqual(row["cause"], "front_preference_override")
        self.assertEqual(row["front_size"], 2)

    def test_infeasible_excluded_and_none_when_no_selection(self):
        ledger = [_entry(0, 0.90, 1.0, 0.1, 1.0, feasible=False),
                  _entry(1, 0.10, 0.5, 0.0, 3.0)]
        row = counterfactual(_arbitration(ledger, 1))
        self.assertEqual(row["scalar_winner_index"], 1)
        self.assertIsNone(counterfactual(
            _arbitration(ledger, None)))

    def test_recompute_mismatch_flagged_not_hidden(self):
        ledger = [_entry(0, 0.30, 1.0, 0.01, 3.0),
                  _entry(1, 0.10, 0.5, 0.0, 5.0)]
        row = counterfactual(_arbitration(ledger, 1))  # 账本写错
        self.assertTrue(row["recompute_mismatch"])

    def test_scalar_homeostasis_term_is_rank_invariant(self):
        # 稳态项 w*margin 对同一步候选为常数：改 margin 不改排序差
        a = {"information_gain": 0.3, "coverage_novelty": 0.5,
             "homeostatic_benefit": 0.0, "cost": 3.0}
        b = {"information_gain": 0.1, "coverage_novelty": 0.5,
             "homeostatic_benefit": 0.05, "cost": 2.0}
        for margin in (-1.0, 0.0, 0.5, 2.0):
            self.assertAlmostEqual(
                scalar_score(a, margin, WEIGHTS)
                - scalar_score(b, margin, WEIGHTS),
                scalar_score(a, 0.0, WEIGHTS)
                - scalar_score(b, 0.0, WEIGHTS))


class PairedTrajectoryTest(unittest.TestCase):
    def _record(self, step, action, arbitration=None, committed=False):
        record = {"step": step, "action": action}
        if arbitration:
            record["arbitration"] = arbitration
        if committed:
            record["structural_change"] = {"committed": True}
        return record

    def test_first_divergence_and_prefix(self):
        ledger = [_entry(0, 0.30, 0.5, 0.0, 5.0),
                  _entry(1, 0.10, 0.5, 0.02, 2.0)]
        arb = _arbitration(ledger, 1, amplitude=0.0)
        pareto = [self._record(0, {"type": "wait"}),
                  self._record(1, {"type": "push", "obj_id": 1},
                               arb, committed=True)]
        scalar = [self._record(0, {"type": "wait"}),
                  self._record(1, {"type": "push", "obj_id": 2}, arb)]
        result = compare_paired(pareto, scalar)
        self.assertEqual(result["first_divergence_step"], 1)
        self.assertEqual(result["identical_prefix_steps"], 1)
        self.assertEqual(result["first_divergence_cause"],
                         "front_preference_override")
        self.assertEqual(
            result["pareto_structural_commit_steps"], [1])
        self.assertEqual(
            result["scalar_structural_commit_steps"], [])

    def test_state_already_diverged_not_attributed(self):
        # 动作分叉步账本已不同（状态携带带入的分叉）：不归因本步
        ledger_a = [_entry(0, 0.30, 0.5, 0.0, 5.0)]
        ledger_b = [_entry(0, 0.10, 0.5, 0.0, 5.0)]
        pareto = [self._record(0, {"type": "push", "obj_id": 1},
                               _arbitration(ledger_a, 0))]
        scalar = [self._record(0, {"type": "toggle", "obj_id": 1},
                               _arbitration(ledger_b, 0, mode="scalar"))]
        result = compare_paired(pareto, scalar)
        self.assertEqual(result["first_divergence_cause"],
                         "state_already_diverged")
        self.assertEqual(result["identical_prefix_steps"], 0)

    def test_identical_trajectories_no_divergence(self):
        records = [self._record(0, {"type": "wait"})]
        result = compare_paired(records, records)
        self.assertIsNone(result["first_divergence_index"])
        self.assertEqual(result["identical_prefix_steps"], 1)


class RealEpisodeConsistencyTest(unittest.TestCase):
    def test_recompute_matches_ledger_both_modes(self):
        for pareto in (True, False):
            cfg = dataclasses.replace(
                SYSTEMS["C"], pareto_arbitration=pareto)
            agent = TanjieAgent(cfg, seed=derive_seed(0, "C", "agent"))
            episode = run_episode(
                agent, "intervene",
                derive_seed(0, "env", "intervene", 0),
                include_step_records=True)
            summary = analyze_records(episode["step_records"])
            self.assertGreater(summary["arbitration_steps"], 0)
            self.assertEqual(summary["recompute_mismatches"], 0)

    def test_step_records_not_retained_by_default(self):
        agent = TanjieAgent(SYSTEMS["C"], seed=1)
        episode = run_episode(agent, "intervene", 123, max_steps=5)
        self.assertNotIn("step_records", episode)


if __name__ == "__main__":
    unittest.main()
