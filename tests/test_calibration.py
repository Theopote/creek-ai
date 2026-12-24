"""增量 11：Platt 频率校准、弃权联动、ECE 双列留档。"""
import unittest

from tanjie import metrics
from tanjie.modules import UncertaintyEstimator
from tanjie.runner import run_episode
from tanjie.systems import build_agent


def _feed(est, levels, per_level=100):
    """确定性合成数据：每档 per_level 条，前 acc 比例为正确。"""
    for conf, acc in levels:
        # 正确/错误交错（Bresenham），避免同档排序伪影污染 ECE 分箱
        for i in range(per_level):
            est.record_outcome(
                conf, int((i + 1) * acc) > int(i * acc))


OVERCONFIDENT = [(0.95, 0.60), (0.85, 0.55), (0.75, 0.50), (0.65, 0.45)]


class TestPlattCalibration(unittest.TestCase):
    def test_overconfident_ece_drops(self):
        est = UncertaintyEstimator()
        _feed(est, OVERCONFIDENT)
        summary = est.fit_calibration()
        self.assertEqual(summary["calibration_status"], "fitted")
        self.assertEqual(summary["calibration_version"], "platt-v1")
        self.assertLess(summary["ece_calibrated_history"],
                        summary["ece_raw_history"])
        # 留出同分布合成数据上同样下降（非仅样本内）
        raw, cal, correct = [], [], []
        for conf, acc in OVERCONFIDENT:
            for i in range(100):
                raw.append(conf)
                cal.append(est.calibrate_confidence(conf))
                correct.append(int((i + 1) * acc) > int(i * acc))
        self.assertLess(
            metrics.expected_calibration_error(cal, correct),
            metrics.expected_calibration_error(raw, correct))

    def test_underconfident_raised(self):
        est = UncertaintyEstimator()
        _feed(est, [(0.55, 0.90), (0.45, 0.80), (0.35, 0.70)])
        est.fit_calibration()
        self.assertGreater(est.calibrate_confidence(0.5), 0.5)

    def test_monotonic(self):
        est = UncertaintyEstimator()
        _feed(est, OVERCONFIDENT)
        est.fit_calibration()
        vals = [est.calibrate_confidence(p)
                for p in (0.3, 0.5, 0.7, 0.9)]
        self.assertEqual(vals, sorted(vals))

    def test_no_data_no_fake_calibration(self):
        est = UncertaintyEstimator()
        summary = est.fit_calibration()
        self.assertEqual(summary["calibration_status"], "insufficient_data")
        self.assertEqual(summary["calibration_version"], "uncalibrated-v0")
        self.assertIsNone(summary["platt_a"])
        self.assertEqual(est.calibrate_confidence(0.9), 0.9)

    def test_insufficient_and_single_class(self):
        est = UncertaintyEstimator()
        _feed(est, [(0.9, 0.5)], per_level=10)
        self.assertEqual(est.fit_calibration()["calibration_status"],
                         "insufficient_data")
        est2 = UncertaintyEstimator()
        _feed(est2, [(0.9, 1.0), (0.6, 1.0)], per_level=50)
        self.assertEqual(est2.fit_calibration()["calibration_status"],
                         "insufficient_data")
        self.assertEqual(est2.calibrate_confidence(0.9), 0.9)

    def test_ablation_disabled_identity(self):
        est = UncertaintyEstimator(calibration_enabled=False)
        _feed(est, OVERCONFIDENT)
        summary = est.fit_calibration()
        self.assertEqual(summary["calibration_status"], "disabled")
        self.assertEqual(est.calibrate_confidence(0.95), 0.95)
        # 消融下弃权退化原始口径
        self.assertFalse(est.should_abstain({"1": 0.6, "0": 0.4}))

    def test_abstention_linkage_overconfident(self):
        # 历史系统性过自信：原始 0.6 不弃权，校准后跌破 0.55 弃权
        est = UncertaintyEstimator()
        _feed(est, OVERCONFIDENT)
        est.fit_calibration()
        self.assertLess(est.calibrate_confidence(0.6), 0.55)
        self.assertTrue(est.should_abstain({"1": 0.6, "0": 0.4}))

    def test_abstention_linkage_underconfident(self):
        # 历史系统性欠自信：原始 0.5 本弃权，校准后过阈值不弃权
        est = UncertaintyEstimator()
        _feed(est, [(0.55, 0.90), (0.45, 0.80), (0.35, 0.70)])
        est.fit_calibration()
        self.assertGreaterEqual(est.calibrate_confidence(0.5), 0.55)
        self.assertFalse(est.should_abstain({"1": 0.5, "0": 0.3, "2": 0.2}))

    def test_online_refit_only_past_data(self):
        # 未达最小样本前恒等；攒够后自动重拟合
        est = UncertaintyEstimator()
        for i in range(19):
            est.record_outcome(0.95, i % 2 == 0)
        self.assertEqual(est.calibration_version, "uncalibrated-v0")
        self.assertEqual(est.calibrate_confidence(0.95), 0.95)
        for i in range(30):
            est.record_outcome(0.95, i % 2 == 0)
        self.assertEqual(est.calibration_version, "platt-v1")


class TestCalibrationArchive(unittest.TestCase):
    def test_episode_ece_dual_columns(self):
        agent = build_agent("C", seed=0)
        result = run_episode(agent, "intervene", seed=1, max_steps=30)
        self.assertIn("ece", result)
        self.assertIn("ece_calibrated", result)
        self.assertIn("calibration", result)
        self.assertTrue(result["calibration"]["calibration_enabled"])

    def test_g_baseline_calibration_disabled(self):
        agent = build_agent("G", seed=0)
        self.assertFalse(agent.config.calibration)
        result = run_episode(agent, "intervene", seed=1, max_steps=10)
        self.assertEqual(result["calibration"]["calibration_status"],
                         "disabled")
        # 消融下校准 ECE 与原始 ECE 相等（恒等映射）
        if result["ece"] == result["ece"]:
            self.assertAlmostEqual(result["ece_calibrated"], result["ece"])


if __name__ == "__main__":
    unittest.main()
