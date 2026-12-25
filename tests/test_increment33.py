"""增量 33：γ/Platt 遗忘加权拟合 stated case（附录草案 E.8）。

合成漂移场景只证明机制按设计跟踪近期缺口，不构成框架证据：
早期系统性欠自信、近期已校准时，遗忘加权拟合应比全历史
拟合更接近恒等（γ→1、Platt 校准置信度→原始置信度）。
"""
import unittest

from tanjie.agent import SystemConfig, TanjieAgent
from tanjie.modules import UncertaintyEstimator
from tanjie.systems import SYSTEMS


def _drift_temperature(forgetting: bool) -> UncertaintyEstimator:
    est = UncertaintyEstimator(forgetting_enabled=forgetting)
    # 早期 400 条：置信 0.6 恒正确（强欠自信）
    est.distribution_history = [({"a": 0.6, "b": 0.4}, "a")] * 400
    # 近期 400 条：置信 0.6、正确率恰 0.6（已校准）
    est.distribution_history += [
        ({"a": 0.6, "b": 0.4}, "a" if i % 5 < 3 else "b")
        for i in range(400)]
    est.fit_temperature()
    return est


def _drift_platt(forgetting: bool) -> UncertaintyEstimator:
    est = UncertaintyEstimator(forgetting_enabled=forgetting)
    est.confidence_history = [(0.6, True)] * 400
    est.confidence_history += [(0.6, i % 5 < 3) for i in range(400)]
    est.fit_calibration()
    return est


class TestForgettingWeights(unittest.TestCase):
    def test_weight_decay_and_ess(self):
        est = UncertaintyEstimator()
        w = est._fit_weights(401)
        self.assertEqual(w[-1], 1.0)
        self.assertAlmostEqual(w[200], 0.5)  # 年龄恰一个半衰期
        self.assertTrue(all(a < b for a, b in zip(w, w[1:])))
        ess = est._effective_sample_size(w)
        self.assertLess(ess, 401)
        self.assertGreater(ess, 200)

    def test_full_history_arm_weights_identity(self):
        est = UncertaintyEstimator(forgetting_enabled=False)
        self.assertEqual(est._fit_weights(50), [1.0] * 50)
        self.assertEqual(est._effective_sample_size([1.0] * 50), 50.0)

    def test_half_life_constant(self):
        self.assertEqual(UncertaintyEstimator.CALIBRATION_HALF_LIFE,
                         200.0)


class TestDriftTracking(unittest.TestCase):
    def test_temperature_tracks_recent_gap(self):
        gamma_forget = _drift_temperature(True).temperature_gamma
        gamma_full = _drift_temperature(False).temperature_gamma
        self.assertIsNotNone(gamma_forget)
        self.assertGreater(gamma_full, 1.2)   # 全历史仍陈旧锐化
        self.assertLess(gamma_forget, gamma_full)
        self.assertLess(abs(gamma_forget - 1.0),
                        abs(gamma_full - 1.0))

    def test_platt_tracks_recent_gap(self):
        conf_forget = _drift_platt(True).calibrate_confidence(0.6)
        conf_full = _drift_platt(False).calibrate_confidence(0.6)
        self.assertGreater(conf_full, 0.7)    # 全历史仍上修
        self.assertLess(abs(conf_forget - 0.6), abs(conf_full - 0.6))

    def test_stationary_history_arms_agree_roughly(self):
        # 无漂移（恒欠自信）时两臂同向锐化，遗忘不翻方向
        for forgetting in (True, False):
            est = UncertaintyEstimator(forgetting_enabled=forgetting)
            est.distribution_history = [
                ({"a": 0.6, "b": 0.4}, "a" if i % 10 < 9 else "b")
                for i in range(300)]
            est.fit_temperature()
            self.assertGreater(est.temperature_gamma, 1.0)


class TestAccountingAndConfig(unittest.TestCase):
    def test_summary_fields(self):
        summary = _drift_temperature(True).calibration_summary()
        self.assertTrue(summary["forgetting_enabled"])
        self.assertEqual(summary["calibration_half_life"], 200.0)
        self.assertLess(summary["temperature_effective_sample_size"],
                        800)
        self.assertEqual(summary["temperature_version"],
                         "temperature-v2-forgetting-draft")
        full = _drift_temperature(False).calibration_summary()
        self.assertFalse(full["forgetting_enabled"])
        self.assertIsNone(full["calibration_half_life"])
        self.assertEqual(full["temperature_effective_sample_size"],
                         800.0)

    def test_fit_charge_same_both_arms(self):
        # 扫描仍遍历全历史，记账 units=n 两臂同价，不静默省费
        forget = _drift_temperature(True)
        full = _drift_temperature(False)
        self.assertAlmostEqual(forget.compute_energy,
                               full.compute_energy)
        self.assertGreater(forget.compute_energy, 0.0)

    def test_config_default_and_ablation_wiring(self):
        self.assertTrue(SystemConfig(name="X").calibration_forgetting)
        agent = TanjieAgent(SYSTEMS["C"], seed=0)
        self.assertTrue(agent.uncertainty.forgetting_enabled)
        import dataclasses
        arm = TanjieAgent(dataclasses.replace(
            SYSTEMS["C"], calibration_forgetting=False), seed=0)
        self.assertFalse(arm.uncertainty.forgetting_enabled)
        # G 校准关闭，遗忘开关不影响基线纯度
        g = TanjieAgent(SYSTEMS["G"], seed=0)
        self.assertFalse(g.uncertainty.calibration_enabled)

    def test_cold_start_gate_unchanged(self):
        est = UncertaintyEstimator()
        est.confidence_history = [(0.6, True)] * 10
        summary = est.fit_calibration()
        self.assertEqual(summary["calibration_status"],
                         "insufficient_data")
        self.assertEqual(est.calibrate_confidence(0.6), 0.6)


if __name__ == "__main__":
    unittest.main()
