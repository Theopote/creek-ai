"""BF01 验收测试（Mlin 规格 §8：解析锚点、已知值、行为）。"""
import math
import unittest

from tanjie import bf01, metrics


def summary(dh, se, n=12):
    # 构造均值 dh、标准误 se 的种子效应：半数 dh+a、半数 dh-a
    a = se * math.sqrt(n) * math.sqrt((n - 1) / n)
    vals = [dh + a] * (n // 2) + [dh - a] * (n - n // 2)
    return bf01.summary_from_seed_deltas(vals)


class TestAnchors(unittest.TestCase):
    def test_normal_prior_closed_form(self):
        tau = 0.707
        for dh, se in [(0, 0.1), (0.3, 0.1), (0, 0.3), (0.8, 0.2)]:
            got = bf01.bayes_factor_01(summary(dh, se), prior_family="normal",
                                       prior_scale=tau).bf01
            want = (math.sqrt((se ** 2 + tau ** 2) / se ** 2)
                    * math.exp(-dh ** 2 / (2 * se ** 2)
                               + dh ** 2 / (2 * (se ** 2 + tau ** 2))))
            self.assertLess(abs(got - want) / want, 1e-3, (dh, se))

    def test_cauchy_known_values(self):
        cases = [(0.0, 0.10, 0.707, 9.03), (0.0, 0.30, 0.707, 3.38),
                 (0.35, 0.10, 0.707, 0.024), (0.80, 0.20, 0.707, 0.00326),
                 (0.0, 0.10, 0.35, 4.70), (0.0, 0.10, 1.0, 12.66)]
        for dh, se, r, want in cases:
            got = bf01.bayes_factor_01(summary(dh, se),
                                       prior_scale=r).bf01
            self.assertLess(abs(got - want) / want, 0.01, (dh, se, r, got))


class TestBehavior(unittest.TestCase):
    def test_monotonic_and_symmetric(self):
        vals = [bf01.bayes_factor_01(summary(dh, 0.15)).bf01
                for dh in [i * 0.05 for i in range(20)]]
        self.assertTrue(all(a > b for a, b in zip(vals, vals[1:])))
        pos = bf01.bayes_factor_01(summary(0.4, 0.15)).bf01
        neg = bf01.bayes_factor_01(summary(-0.4, 0.15)).bf01
        self.assertLess(abs(pos - neg) / pos, 1e-9)

    def test_sensitivity_order_and_prior_sensitive(self):
        res = bf01.bayes_factor_01(summary(0.0, 0.10))
        scales = [r for r, _v in res.sensitivity]
        values = [v for _r, v in res.sensitivity]
        self.assertEqual(scales, [0.35, 0.707, 1.0])
        self.assertTrue(values[0] < values[1] < values[2])
        # se=0.3: 主尺度约 3.38>3，r=0.35 档低于 3 -> 先验敏感
        res2 = bf01.bayes_factor_01(summary(0.0, 0.30))
        self.assertTrue(res2.prior_sensitive)

    def test_seed_summary_pairing(self):
        scores = {}
        for seed in range(12):
            for ep in range(30):
                scores[(seed, "C", ep)] = 0.10
                scores[(seed, "B-vis", ep)] = 0.25
        s = bf01.seed_effect_summary(scores, metric="brier",
                                     stage="intervene",
                                     metric_higher_is_better=False,
                                     target="C", baseline="B-vis")
        self.assertEqual(s.n_seeds, 12)
        self.assertAlmostEqual(s.delta_hat, 0.15 / 0.15)
        del scores[(0, "C", 0)]
        with self.assertRaises(ValueError):
            bf01.seed_effect_summary(scores, metric_higher_is_better=False,
                                     target="C", baseline="B-vis")

    def test_degenerate_and_insufficient(self):
        res = bf01.bayes_factor_01(
            bf01.summary_from_seed_deltas([0.1] * 12))
        self.assertEqual(res.status, "degenerate_se")
        res = bf01.bayes_factor_01(summary(0.0, 0.1, n=5))
        self.assertEqual(res.status, "insufficient_seeds")
        with self.assertRaises(ValueError):
            bf01.bayes_factor_01(
                bf01.summary_from_seed_deltas([float("nan")] * 12))

    def test_conflict_matrix(self):
        cases = {(True, 5.0): "equivalent_confirmed",
                 (True, 1.0): "equivalent_tost_only",
                 (True, 0.1): "conflict_flag",
                 (False, 5.0): "null_supported_not_equivalent",
                 (False, 1.0): "inconclusive",
                 (False, 0.1): "effect_supported"}
        for (eq, bf), want in cases.items():
            self.assertEqual(bf01.joint_verdict(eq, bf), want)

    def test_rope(self):
        self.assertGreater(
            bf01.bayes_factor_01(summary(0.0, 0.05)).rope_bf, 3)
        self.assertLess(
            bf01.bayes_factor_01(summary(1.0, 0.05)).rope_bf, 1 / 3)

    def test_metrics_wrapper_and_verdict(self):
        self.assertIsNone(metrics.bayes_factor_01([0.1] * 5, [0.1] * 5))
        verdict = metrics.falsification_verdict(
            {"intervention_brier": [0.20 + 0.001 * (i % 3) for i in range(12)],
             "transfer_brier": [0.20 + 0.001 * (i % 3) for i in range(12)]},
            {"intervention_brier": [0.20 + 0.001 * ((i + 1) % 3)
                                    for i in range(12)],
             "transfer_brier": [0.20 + 0.001 * ((i + 1) % 3)
                                for i in range(12)]},
            ece_by_stage=[0.01] * 4)
        self.assertIn("bf01", verdict["details"]["intervention_brier"])
        self.assertIn("joint_verdict",
                      verdict["details"]["intervention_brier"])


if __name__ == "__main__":
    unittest.main()
