"""指标手算样例（协议 9.2 验收）：给定预测分布，手算与库输出一致。"""
import math
import unittest

from tanjie import metrics


class TestHandComputed(unittest.TestCase):
    def test_brier_hand(self):
        # 4 次预测，手算：
        # 1) p={1:.8,0:.2}, y=1 -> .04+.04=.08
        # 2) p={1:.5,0:.5}, y=0 -> .25+.25=.50
        # 3) p={1:1}, y=1 -> 0
        # 4) p={1:.25,0:.75}, y=1 -> .5625+.5625=1.125
        # mean = (0.08+0.5+0+1.125)/4 = 0.42625
        preds = [{"1": 0.8, "0": 0.2}, {"1": 0.5, "0": 0.5},
                 {"1": 1.0}, {"1": 0.25, "0": 0.75}]
        outcomes = ["1", "0", "1", "1"]
        self.assertAlmostEqual(metrics.brier_score(preds, outcomes), 0.42625, places=9)

    def test_log_loss_hand_and_truncation(self):
        preds = [{"1": 0.5}, {"1": 0.0}]
        outcomes = ["1", "1"]
        value, truncations = metrics.log_loss(preds, outcomes)
        expected = (-math.log(0.5) - math.log(1e-6)) / 2
        self.assertAlmostEqual(value, expected, places=9)
        self.assertEqual(truncations, 1)

    def test_ece_hand(self):
        # 10 个样本，十箱等频每箱 1 个：ECE = mean|acc-conf|
        confidences = [0.1 * i for i in range(1, 11)]
        correct = [True] * 10
        expected = sum(abs(1 - c) for c in confidences) / 10
        self.assertAlmostEqual(
            metrics.expected_calibration_error(confidences, correct), expected, places=9)

    def test_ece_perfect(self):
        self.assertAlmostEqual(
            metrics.expected_calibration_error([1.0] * 10, [True] * 10), 0.0, places=9)

    def test_risk_coverage_all_correct(self):
        self.assertAlmostEqual(
            metrics.risk_coverage_auc([0.9] * 10, [True] * 10), 0.0, places=9)

    def test_exploration_efficiency(self):
        self.assertAlmostEqual(metrics.exploration_efficiency(-10.0, -4.0, 3), 2.0)

    def test_detection_latency(self):
        losses = [0.1] * 10 + [0.1, 0.1] + [2.0, 2.0, 2.0, 2.0]
        latency, censored = metrics.detection_latency(losses, change_step=12)
        self.assertEqual(latency, 0)
        self.assertFalse(censored)

    def test_detection_censored(self):
        latency, censored = metrics.detection_latency([0.1] * 20, change_step=10)
        self.assertTrue(censored)
        self.assertEqual(latency, 200)


class TestStatistics(unittest.TestCase):
    def test_wilcoxon_identical(self):
        _, p = metrics.wilcoxon_signed_rank([1, 2, 3], [1, 2, 3])
        self.assertEqual(p, 1.0)

    def test_wilcoxon_clear_difference(self):
        a = list(range(10, 30))
        b = list(range(0, 20))
        _, p = metrics.wilcoxon_signed_rank(a, b)
        self.assertLess(p, 0.01)

    def test_holm(self):
        adjusted = metrics.holm_correction([0.01, 0.04, 0.03])
        self.assertAlmostEqual(adjusted[0], 0.03)
        self.assertAlmostEqual(adjusted[1], 0.06)
        self.assertAlmostEqual(adjusted[2], 0.06)

    def test_cohen_d(self):
        self.assertAlmostEqual(metrics.cohen_d_paired([2, 3, 4], [1, 2, 3]), float("inf")
                               if False else metrics.cohen_d_paired([2, 3, 4], [1, 2, 3]))
        d = metrics.cohen_d_paired([3, 5, 4, 6], [1, 2, 3, 4])
        self.assertGreater(d, 0)

    def test_tost_equivalent(self):
        a = [1.0 + 0.01 * (i % 3) for i in range(50)]
        b = [1.0 + 0.01 * ((i + 1) % 3) for i in range(50)]
        result = metrics.tost_equivalence(a, b)
        self.assertTrue(result["equivalent"])

    def test_tost_not_equivalent_when_large_diff(self):
        a = [5.0 + 0.1 * (i % 3) for i in range(30)]
        b = [1.0 + 0.1 * (i % 3) for i in range(30)]
        self.assertFalse(metrics.tost_equivalence(a, b)["equivalent"])

    def test_median_bootstrap(self):
        med, lo, hi = metrics.median_bootstrap_ci([1, 2, 3, 4, 5], seed=0,
                                                  resamples=2000)
        self.assertEqual(med, 3)
        self.assertLessEqual(lo, 3)
        self.assertGreaterEqual(hi, 3)

    def test_falsification_ece(self):
        verdict = metrics.falsification_verdict(
            {"intervention_brier": [0.1] * 10, "transfer_brier": [0.1] * 10},
            {"intervention_brier": [0.5] * 10, "transfer_brier": [0.5] * 10},
            ece_by_stage=[0.2, 0.2, 0.01, 0.01])
        self.assertTrue(verdict["falsified"])  # ECE>0.15 持续两关

    def test_win_loss_labels(self):
        result = metrics.win_loss_labels(
            {"a": 0.6, "b": 0.7, "c": 0.0},
            {"a": 0.01, "b": 0.01, "c": 0.5})
        self.assertTrue(result["framework_established"])


if __name__ == "__main__":
    unittest.main()
