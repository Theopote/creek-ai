"""增量 21 stated case：分布温度校准 + 测试数归因。

试点 e 诊断：C 干预关中位未胜 G（配对中位 +0.002、胜场
7/15），但均值大胜——输的 8 场每场只输 +0.002..+0.031，
赢的 7 场大赢。机制：两动作均系统性欠自信（toggle 准确率
1.0/置信 0.778，push 准确率 0.831/置信 0.674），先验伪计数
钝化分布锐度，典型回合 Brier 被欠自信地板抬高；Platt 只校
置信标量、登记分布未校准（README 明示未做）。本增量落地
分布温度校准 γ（自身对账历史在线拟合）。
证据见 docs/pilot-2026-12-24f.md。合成数值非框架证据。
"""
import math
import random
import unittest

from tanjie.modules import UncertaintyEstimator


def _feed(u, dist, p_top, n=200, seed=0):
    rng = random.Random(seed)
    top = max(dist, key=dist.get)
    other = [c for c in dist if c != top][0]
    for _ in range(n):
        u.record_distribution_outcome(
            dist, top if rng.random() < p_top else other)


class TestTemperatureCalibration(unittest.TestCase):
    def test_underconfident_history_sharpens(self):
        u = UncertaintyEstimator()
        _feed(u, {"0": 0.6, "1": 0.3, "2": 0.1}, p_top=0.9)
        self.assertIsNotNone(u.temperature_gamma)
        self.assertGreater(u.temperature_gamma, 1.0)
        cal = u.calibrate_distribution({"0": 0.6, "1": 0.3, "2": 0.1})
        self.assertGreater(cal["0"], 0.6)
        self.assertAlmostEqual(sum(cal.values()), 1.0)

    def test_overconfident_history_flattens(self):
        u = UncertaintyEstimator()
        _feed(u, {"0": 0.9, "1": 0.07, "2": 0.03}, p_top=0.6)
        self.assertIsNotNone(u.temperature_gamma)
        self.assertLess(u.temperature_gamma, 1.0)
        cal = u.calibrate_distribution({"0": 0.9, "1": 0.07, "2": 0.03})
        self.assertLess(cal["0"], 0.9)

    def test_insufficient_data_identity(self):
        u = UncertaintyEstimator()
        _feed(u, {"0": 0.6, "1": 0.4}, p_top=0.9, n=10)
        self.assertIsNone(u.temperature_gamma)
        self.assertEqual(u.calibrate_distribution({"0": 0.6, "1": 0.4}),
                         {"0": 0.6, "1": 0.4})
        self.assertEqual(u.calibration_summary()["temperature_status"],
                         "insufficient_data")

    def test_disabled_identity_g_purity(self):
        # G 基线 calibration=False：温度校准同样关闭保纯度
        u = UncertaintyEstimator(calibration_enabled=False)
        _feed(u, {"0": 0.6, "1": 0.3, "2": 0.1}, p_top=0.9)
        self.assertIsNone(u.temperature_gamma)
        self.assertEqual(
            u.calibrate_distribution({"0": 0.6, "1": 0.3, "2": 0.1}),
            {"0": 0.6, "1": 0.3, "2": 0.1})

    def test_temperature_switch_isolates_from_platt(self):
        u = UncertaintyEstimator(temperature_enabled=False)
        _feed(u, {"0": 0.6, "1": 0.3, "2": 0.1}, p_top=0.9)
        self.assertIsNone(u.temperature_gamma)
        self.assertEqual(u.calibration_summary()["temperature_status"],
                         "disabled")

    def test_argmax_and_order_preserved(self):
        u = UncertaintyEstimator()
        _feed(u, {"0": 0.6, "1": 0.3, "2": 0.1}, p_top=0.9)
        dist = {"-1": 0.05, "0": 0.5, "1": 0.35, "2": 0.1}
        cal = u.calibrate_distribution(dist)
        self.assertEqual(max(cal, key=cal.get), "0")
        self.assertEqual(sorted(cal, key=cal.get),
                         sorted(dist, key=dist.get))

    def test_gamma_within_bounds(self):
        u = UncertaintyEstimator()
        _feed(u, {"0": 0.51, "1": 0.49}, p_top=0.99, n=400)
        self.assertLessEqual(u.temperature_gamma,
                             UncertaintyEstimator.TEMPERATURE_MAX)
        self.assertGreaterEqual(u.temperature_gamma,
                                UncertaintyEstimator.TEMPERATURE_MIN)

    def test_holdout_nll_improves_underconfident(self):
        u = UncertaintyEstimator()
        dist = {"0": 0.6, "1": 0.3, "2": 0.1}
        _feed(u, dist, p_top=0.9, seed=1)
        cal = u.calibrate_distribution(dist)

        def nll(d):
            return -(0.9 * math.log(d["0"]) + 0.1 * math.log(d["1"]))
        self.assertLess(nll(cal), nll(dist))


if __name__ == "__main__":
    unittest.main()
