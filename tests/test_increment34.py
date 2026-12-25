"""增量 34：冷启动最小样本原始条数口径 stated case（附录 E.2）。

钉住 Mlin 增量 33 审核补明项：Platt 与温度的最小样本
20/正负各 3 均按原始条数判定；ESS 与加权类别权重和
只留档，不参与门禁或重拟合触发。合成历史只证明口径
按设计执行，不构成框架证据。
"""
import unittest

from tanjie.modules import UncertaintyEstimator


class TestRawCountColdStartGate(unittest.TestCase):
    def test_platt_gate_uses_raw_counts_not_weighted_class_sum(self):
        est = UncertaintyEstimator()
        # 3 条少数类恰为最旧三条：原始计数达标（20/3），
        # 但加权少数类权重和约 2.82 < 3。
        est.confidence_history = [(0.6, False)] * 3 + [(0.6, True)] * 17
        weights = est._fit_weights(len(est.confidence_history))
        self.assertLess(sum(weights[:3]), 3.0)
        summary = est.fit_calibration()
        self.assertEqual(summary["calibration_status"], "fitted")
        self.assertAlmostEqual(
            summary["platt_effective_sample_size"], 19.992, places=3)

    def test_temperature_gate_uses_raw_counts_not_weighted_class_sum(self):
        est = UncertaintyEstimator()
        est.distribution_history = (
            [({"a": 0.6, "b": 0.4}, "b")] * 3
            + [({"a": 0.6, "b": 0.4}, "a")] * 17)
        weights = est._fit_weights(len(est.distribution_history))
        self.assertLess(sum(weights[:3]), 3.0)
        summary = est.fit_temperature()
        self.assertEqual(summary["temperature_status"], "fitted")
        self.assertAlmostEqual(
            summary["temperature_effective_sample_size"], 19.992,
            places=3)

    def test_old_minority_does_not_block_refit_by_effective_count(self):
        # 已知限制明示（附录 E.2）：原始门禁不保证近期类别
        # 支持充足；旧少数类权重近于 0 时仍可拟合，ESS 只
        # 作留档呈现，不回头改判 insufficient_data。
        est = UncertaintyEstimator()
        est.confidence_history = [(0.6, False)] * 3 + [(0.6, True)] * 997
        weights = est._fit_weights(len(est.confidence_history))
        self.assertLess(sum(weights[:3]), 0.1)
        summary = est.fit_calibration()
        self.assertEqual(summary["calibration_status"], "fitted")
        self.assertLess(summary["platt_effective_sample_size"], 1000)

    def test_below_raw_minimum_stays_insufficient_and_refit_is_raw(self):
        est = UncertaintyEstimator()
        est.confidence_history = [(0.6, False)] * 3 + [(0.6, True)] * 16
        summary = est.fit_calibration()
        self.assertEqual(summary["calibration_status"],
                         "insufficient_data")

        # 重拟合触发按新增原始条数：拟合于 n=20 后，新增
        # 9 条不重拟合、第 10 条触发（不按 ESS 增量）。
        est.record_outcome(0.6, True)
        self.assertEqual(est.calibration_summary()["fitted_at_n"], 20)
        for _ in range(9):
            est.record_outcome(0.6, True)
        self.assertEqual(est.calibration_summary()["fitted_at_n"], 20)
        est.record_outcome(0.6, True)
        self.assertEqual(est.calibration_summary()["fitted_at_n"], 30)


if __name__ == "__main__":
    unittest.main()
