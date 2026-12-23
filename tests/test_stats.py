"""分层模型 / 功效模拟 / distinct 分层分析（协议 11.2、2.3）。

功效类测试用小 reps 与固定 seed（可复现）；断言带蒙特卡洛容差，
不断言精确功效数值。
"""
import random
import unittest

from tanjie import stats
from tanjie.stats import (hierarchical_paired_analysis,
                          paired_systems_bootstrap, power_table,
                          recommend_scale, simulate_power,
                          stratified_paired_analysis)


class TestDistributionTools(unittest.TestCase):
    def test_t_critical_known_values(self):
        self.assertAlmostEqual(stats._t_critical(4, 0.05), 2.7764, places=3)
        self.assertAlmostEqual(stats._t_critical(9, 0.05), 2.2622, places=3)
        self.assertAlmostEqual(stats._t_critical(30, 0.05), 2.0423, places=3)

    def test_chi2_sf_known_values(self):
        self.assertAlmostEqual(stats._chi2_sf(3.841, 1), 0.05, places=3)
        self.assertAlmostEqual(stats._chi2_sf(5.991, 2), 0.05, places=3)
        self.assertEqual(stats._chi2_sf(0.0, 3), 1.0)


class TestHierarchical(unittest.TestCase):
    def test_known_effect_recovered(self):
        rng = random.Random(7)
        groups = [[0.35 + rng.gauss(0, 0.3) + rng.gauss(0, 0.9)
                   for _ in range(30)] for _ in range(12)]
        # 种子效应逐种子固定（上式逐回合重抽会低估 ICC，此处只验均值）
        res = hierarchical_paired_analysis(groups, bootstrap_resamples=500)
        self.assertAlmostEqual(res["estimate"], 0.35, delta=0.15)
        self.assertLess(res["ci_t"][0], res["estimate"])
        self.assertGreater(res["ci_t"][1], res["estimate"])
        self.assertLess(res["p_value"], 0.05)
        self.assertEqual(res["df"], 11)
        self.assertEqual(res["n_episodes"], 360)

    def test_icc_reflects_seed_variance(self):
        rng = random.Random(3)
        high = [[u + rng.gauss(0, 0.2) for _ in range(20)]
                for u in (-1.0, -0.5, 0.0, 0.5, 1.0, 1.5)]
        low = [[rng.gauss(0, 1.0) for _ in range(20)] for _ in range(6)]
        self.assertGreater(
            hierarchical_paired_analysis(high, bootstrap_resamples=0)["icc"],
            0.8)
        self.assertLess(
            hierarchical_paired_analysis(low, bootstrap_resamples=0)["icc"],
            0.3)

    def test_bootstrap_reproducible(self):
        rng = random.Random(1)
        groups = [[rng.gauss(0.2, 1.0) for _ in range(15)]
                  for _ in range(8)]
        a = hierarchical_paired_analysis(groups, bootstrap_resamples=300,
                                         bootstrap_seed=42)
        b = hierarchical_paired_analysis(groups, bootstrap_resamples=300,
                                         bootstrap_seed=42)
        self.assertEqual(a["ci_bootstrap"], b["ci_bootstrap"])
        self.assertLessEqual(a["ci_bootstrap"][0], a["ci_bootstrap"][1])

    def test_single_seed_flagged(self):
        res = hierarchical_paired_analysis([[0.1, 0.2, 0.3, 0.4]],
                                           bootstrap_resamples=0)
        self.assertTrue(any("不可辨识" in n for n in res["notes"]))
        self.assertIsNone(res["ci_bootstrap"])


class TestPairedSystemsBootstrap(unittest.TestCase):
    def _eight_systems(self):
        # 同题难度逐（种子,回合）共同，系统间只有固定偏移：
        # 配对保持时 diff 恒定、区间宽度为 0；独立重抽则宽度显著 >0
        rng = random.Random(11)
        difficulty = [[rng.gauss(0, 1.0) for _ in range(30)]
                      for _ in range(12)]
        return {f"S{k}": [[difficulty[s][i] + 0.1 * k
                           for i in range(30)] for s in range(12)]
                for k in range(8)}

    def test_pairing_preserved_across_eight_systems(self):
        res = paired_systems_bootstrap(self._eight_systems(),
                                       reference="S0",
                                       bootstrap_resamples=500,
                                       bootstrap_seed=3)
        self.assertEqual(len(res["systems"]), 8)
        for name, diff in res["diff_vs_reference"].items():
            k = int(name[1:])
            self.assertAlmostEqual(diff["estimate"], -0.1 * k, places=9)
            lo, hi = diff["ci_bootstrap"]
            self.assertAlmostEqual(hi - lo, 0.0, places=9)
        # 单系统区间则应反映同题难度方差，宽度显著大于 0
        lo, hi = res["systems"]["S0"]["ci_bootstrap"]
        self.assertGreater(hi - lo, 0.1)

    def test_resample_indices_seed_then_episode(self):
        rng = random.Random(0)
        indices = stats._hierarchical_resample_indices([5, 7, 9], rng)
        self.assertEqual(len(indices), 3)  # 先抽 S 个种子组
        for group in indices:
            seed_ids = {si for si, _ in group}
            self.assertEqual(len(seed_ids), 1)  # 组内同属一个种子
            si = seed_ids.pop()
            self.assertEqual(len(group), [5, 7, 9][si])
            self.assertTrue(all(0 <= ei < [5, 7, 9][si]
                                for _, ei in group))

    def test_shape_mismatch_rejected_not_silently_aligned(self):
        scores = self._eight_systems()
        scores["S7"] = scores["S7"][:11]  # 少一个种子
        with self.assertRaises(ValueError):
            paired_systems_bootstrap(scores, bootstrap_resamples=10)
        scores = self._eight_systems()
        scores["S7"][0] = scores["S7"][0][:29]  # 少一个回合
        with self.assertRaises(ValueError):
            paired_systems_bootstrap(scores, bootstrap_resamples=10)


class TestPower(unittest.TestCase):
    def test_power_monotonic_in_effect(self):
        rows = power_table(seed_counts=(8,), episode_counts=(20,),
                           effect_sizes=(0.0, 0.35, 0.5),
                           reps=400, seed=5)
        powers = [r["power"] for r in rows]
        self.assertEqual(powers, sorted(powers))  # 共同随机数保证单调
        self.assertGreater(powers[2], powers[0] + 0.3)

    def test_zero_effect_false_positive_approx_alpha(self):
        res = simulate_power(10, 20, 0.0, reps=1000, seed=1)
        self.assertGreaterEqual(res["power"], 0.02)
        self.assertLessEqual(res["power"], 0.09)

    def test_more_seeds_more_power(self):
        small = simulate_power(5, 30, 0.35, reps=500, seed=2)
        large = simulate_power(15, 30, 0.35, reps=500, seed=2)
        self.assertGreater(large["power"], small["power"] + 0.25)

    def test_recommend_scale_structure(self):
        out = recommend_scale(seed_counts=(5, 20), episode_counts=(10, 30),
                              reps=300, seed=0)
        self.assertIsNotNone(out["recommendation"])
        self.assertGreaterEqual(out["recommendation"]["power"], 0.8)
        self.assertEqual(len(out["table"]), 4)


class TestStratified(unittest.TestCase):
    def _records(self):
        rng = random.Random(11)
        records = []
        # distinct=2 层效应 +0.6，distinct=3 层效应 +0.2
        for seed in range(8):
            for _ in range(20):
                records.append({"master_seed": seed,
                                "diff": 0.6 + rng.gauss(0, 0.5),
                                "distinct_type_count": 2})
                records.append({"master_seed": seed,
                                "diff": 0.2 + rng.gauss(0, 0.5),
                                "distinct_type_count": 3})
        return records

    def test_pooled_between_strata_and_direction(self):
        res = stratified_paired_analysis(self._records(),
                                         bootstrap_resamples=200)
        est2 = res["strata"][2]["estimate"]
        est3 = res["strata"][3]["estimate"]
        self.assertGreater(est2, est3)
        # 合并估计必在两层估计之间且方向为正
        self.assertGreaterEqual(res["pooled_estimate"], min(est2, est3))
        self.assertLessEqual(res["pooled_estimate"], max(est2, est3))
        self.assertGreater(res["pooled_estimate"], 0.0)
        self.assertAlmostEqual(sum(res["stratum_weights"].values()), 1.0)
        self.assertEqual(res["heterogeneity_df"], 1)
        self.assertIn("确定性变换", res["covariate_note"])

    def test_crude_reported_for_comparison(self):
        res = stratified_paired_analysis(self._records(),
                                         bootstrap_resamples=0)
        self.assertIn("estimate", res["crude"])
        self.assertEqual(res["crude"]["n_episodes"], 320)

    def test_empty_records_raise(self):
        with self.assertRaises(ValueError):
            stratified_paired_analysis([])


if __name__ == "__main__":
    unittest.main()
