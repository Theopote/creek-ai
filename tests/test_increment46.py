"""增量 46 stated case：C/F 唯一变量 + 预写判读线。"""
import dataclasses
import unittest

from structure_ablation import (EPISODES_PER_STAGE, MAX_STEPS, SEEDS,
                                judge_stage, paired_diffs)
from tanjie.systems import SYSTEMS


class TestIncrement46(unittest.TestCase):
    def test_cf_differ_only_in_structural_switch(self):
        c = dataclasses.asdict(SYSTEMS["C"])
        f = dataclasses.asdict(SYSTEMS["F"])
        diff = {k for k in c if c[k] != f[k]}
        self.assertEqual(diff, {"name", "description",
                                "structural_plasticity",
                                "frozen_topology"})

    def test_within_internal_pilot_cap(self):
        self.assertLessEqual(len(SEEDS), 8)
        self.assertLessEqual(EPISODES_PER_STAGE, 20)
        self.assertLessEqual(MAX_STEPS, 200)
        self.assertTrue(set(SEEDS).isdisjoint(range(101, 109)))

    def test_direction_established_needs_median_and_6_of_8(self):
        ok = judge_stage([[0.01]] * 6 + [[-0.01]] * 2)
        self.assertTrue(ok["direction_established"])
        scattered = judge_stage([[0.01]] * 5 + [[-0.01]] * 3)
        self.assertFalse(scattered["direction_established"])
        zero = judge_stage([[0.0]] * 8)
        self.assertFalse(zero["direction_established"])
        negative = judge_stage([[-0.01]] * 8)
        self.assertFalse(negative["direction_established"])

    def test_paired_diffs_shift_exposed_only(self):
        def ep(seed, brier, exposed=True):
            return {"seed": seed, "brier": brier,
                    "shift_exposed": exposed}
        c = {"stage_results": {"shift": [ep(1, 0.1), ep(2, 0.1, False)]}}
        f = {"stage_results": {"shift": [ep(1, 0.3), ep(2, 0.3)]}}
        self.assertAlmostEqual(paired_diffs(c, f, "shift")[0], 0.2)


if __name__ == "__main__":
    unittest.main()
