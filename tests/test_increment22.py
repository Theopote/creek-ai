"""增量 22 stated case：温度与 Platt 串联纪律。

增量 21 并行口径缺陷：温度拟合原始分布、Platt 拟合原始
置信度，两级吃同一欠/过自信残差却各走一通道——登记信念
（温度后分布）与弃权/ECE 信念（Platt 后标量）不一致，且
若事后把 Platt 作用到温度后置信度会双重修正过冲。本增量
钉串联顺序与残差分离：原始分布→温度→温度后置信度→
Platt 残差；温度吃原始分布对账，Platt 吃预测时点温度后
置信度对账。合成数值非框架证据。
"""
import random
import unittest

from tanjie import costs
from tanjie.env import GridWorldEnv, make_agent_interface
from tanjie.modules import UncertaintyEstimator
from tanjie.systems import build_agent

DIST = {"0": 0.6, "1": 0.3, "2": 0.1}  # top 0.6，真实正确率 0.9（欠自信）


def _feed_both(u, n=200, seed=0, serial=True):
    """同源事件双口径喂养：温度吃原始分布，Platt 吃链输入。"""
    rng = random.Random(seed)
    for _ in range(n):
        correct = rng.random() < 0.9
        chain = u.apply_calibration_chain(DIST, serial=serial)
        u.record_outcome(chain["platt_input"], correct)
        u.record_distribution_outcome(DIST, "0" if correct else "1")


class TestSerialChainOrder(unittest.TestCase):
    def test_chain_is_temperature_then_platt_residual(self):
        u = UncertaintyEstimator()
        _feed_both(u)
        self.assertGreater(u.temperature_gamma, 1.0)  # 欠自信锐化
        chain = u.apply_calibration_chain(DIST)
        self.assertEqual(chain["raw_confidence"], 0.6)
        self.assertGreater(chain["temperature_confidence"], 0.6)
        self.assertEqual(chain["platt_input"],
                         chain["temperature_confidence"])
        self.assertAlmostEqual(
            chain["calibrated_confidence"],
            u.calibrate_confidence(chain["temperature_confidence"]))
        # 登记分布与弃权信念同一链：温度后 top 即 Platt 输入
        self.assertAlmostEqual(max(chain["calibrated_dist"].values()),
                               chain["temperature_confidence"])

    def test_no_double_correction_overshoot(self):
        # 串联：Platt 只吃温度后残差，最终置信贴近真实 0.9
        serial = UncertaintyEstimator()
        _feed_both(serial, serial=True)
        serial_conf = serial.apply_calibration_chain(
            DIST)["calibrated_confidence"]
        self.assertLess(abs(serial_conf - 0.9), 0.08)
        # 互吃演示：Platt 以原始置信度训练（并行口径）再作用
        # 于温度后置信度，同一残差修两遍→过冲高于串联
        parallel = UncertaintyEstimator()
        _feed_both(parallel, serial=False)
        temp_conf = parallel.apply_calibration_chain(
            DIST)["temperature_confidence"]
        naive = parallel.calibrate_confidence(temp_conf)
        self.assertGreater(naive, serial_conf + 0.03)

    def test_parallel_ablation_input_is_raw(self):
        u = UncertaintyEstimator()
        _feed_both(u, serial=False)
        chain = u.apply_calibration_chain(DIST, serial=False)
        self.assertEqual(chain["platt_input"], 0.6)
        self.assertGreater(chain["temperature_confidence"], 0.6)


class TestFitDataSeparation(unittest.TestCase):
    def test_temperature_fit_ignores_confidence_history(self):
        a, b = UncertaintyEstimator(), UncertaintyEstimator()
        rng = random.Random(1)
        for _ in range(120):
            cat = "0" if rng.random() < 0.9 else "1"
            a.record_distribution_outcome(DIST, cat)
            b.record_distribution_outcome(DIST, cat)
            b.record_outcome(0.99, False)  # 污染 Platt 历史不影响 γ
        self.assertAlmostEqual(a.temperature_gamma, b.temperature_gamma)

    def test_platt_fit_ignores_distribution_history(self):
        a, b = UncertaintyEstimator(), UncertaintyEstimator()
        rng = random.Random(2)
        for _ in range(120):
            conf, correct = 0.85, rng.random() < 0.9
            a.record_outcome(conf, correct)
            b.record_outcome(conf, correct)
            b.record_distribution_outcome(DIST, "1")  # 污染温度历史
        sa, sb = a.calibration_summary(), b.calibration_summary()
        self.assertAlmostEqual(sa["platt_a"], sb["platt_a"])
        self.assertAlmostEqual(sa["platt_b"], sb["platt_b"])

    def test_agent_histories_carry_chain_inputs(self):
        agent = build_agent("C", seed=0)
        env = GridWorldEnv()
        obs = env.reset(seed=7, rule_set_id="serial-chain-test")
        interface = make_agent_interface(env)
        agent.begin_episode("intervene")
        outcomes = []
        for _ in range(80):
            obs, record = agent.act(interface, obs, "intervene")
            if record.get("outcome"):
                outcomes.append(record["outcome"])
            if record.get("done"):
                break
        u = agent.uncertainty
        self.assertTrue(outcomes)
        # 两历史同源同长（每对账事件各一条），口径不同：
        # Platt 历史=预测时点温度后置信度，温度历史=原始分布
        self.assertEqual(len(u.confidence_history), len(outcomes))
        self.assertEqual(len(u.distribution_history), len(outcomes))
        self.assertEqual(
            [c for c, _ in u.confidence_history],
            [o["temperature_confidence"] for o in outcomes])
        self.assertEqual(
            [d for d, _ in u.distribution_history],
            [o["raw_predicted_dist"] for o in outcomes])
        self.assertTrue(all(o["calibration_serial"] for o in outcomes))


class TestChainCostAccounting(unittest.TestCase):
    def test_application_charges_once_disabled_free(self):
        u = UncertaintyEstimator()
        before = u.compute_energy
        u.apply_calibration_chain(DIST)
        self.assertAlmostEqual(
            u.compute_energy - before,
            costs.COMPUTE_ENERGY_COSTS["uncertainty_decompose"])
        g = UncertaintyEstimator(calibration_enabled=False)
        chain = g.apply_calibration_chain(DIST)
        self.assertEqual(g.compute_energy, 0.0)  # G 纯度不收费
        self.assertEqual(chain["calibrated_confidence"], 0.6)
        self.assertEqual(chain["calibrated_dist"], DIST)

    def test_both_fits_charge_own_history(self):
        u = UncertaintyEstimator()
        _feed_both(u, n=60)
        per = costs.COMPUTE_ENERGY_COSTS["calibration_fit_per_sample"]
        before = u.compute_energy
        u.fit_temperature()
        self.assertAlmostEqual(
            u.compute_energy - before,
            per * len(u.distribution_history))
        before = u.compute_energy
        u.fit_calibration()
        self.assertAlmostEqual(
            u.compute_energy - before,
            per * len(u.confidence_history))

    def test_temperature_off_platt_input_raw(self):
        u = UncertaintyEstimator(temperature_enabled=False)
        _feed_both(u, n=60)
        chain = u.apply_calibration_chain(DIST)
        self.assertIsNone(chain["temperature_gamma"])
        self.assertEqual(chain["temperature_confidence"], 0.6)
        self.assertEqual(chain["platt_input"], 0.6)

    def test_summary_archives_chain_discipline(self):
        s = UncertaintyEstimator().calibration_summary()
        self.assertEqual(s["calibration_chain"],
                         "temperature->platt-residual")
        self.assertEqual(s["platt_fit_input"],
                         "post_temperature_top_confidence")
        self.assertEqual(s["temperature_fit_input"],
                         "raw_distribution_outcome")


if __name__ == "__main__":
    unittest.main()
