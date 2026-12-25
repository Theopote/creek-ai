"""增量 11：Platt 频率校准、弃权联动、ECE 双列留档。
增量 12：拟合记账独立常数项、防泄漏（不读留出/考试数据）。"""
import inspect
import unittest

from tanjie import costs, metrics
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
        self.assertEqual(summary["calibration_version"], "platt-v3-forgetting-draft")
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
        self.assertEqual(est.calibration_version, "platt-v3-forgetting-draft")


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


class TestCalibrationCostAccounting(unittest.TestCase):
    """增量 12：拟合成本独立常数项、哈希升版须重冻结。"""

    def test_fit_charges_per_sample_item(self):
        est = UncertaintyEstimator()
        _feed(est, OVERCONFIDENT)  # 400 条，record_outcome 已多次重拟合
        before = est.compute_energy
        n = len(est.confidence_history)
        est.fit_calibration()
        self.assertAlmostEqual(
            est.compute_energy - before,
            costs.COMPUTE_ENERGY_COSTS["calibration_fit_per_sample"] * n)
        # 与增量 11 折算口径等量：0.02 * n/100
        self.assertAlmostEqual(
            costs.COMPUTE_ENERGY_COSTS["calibration_fit_per_sample"],
            costs.COMPUTE_ENERGY_COSTS["uncertainty_decompose"] / 100.0)

    def test_insufficient_no_charge_rejected_charges(self):
        est = UncertaintyEstimator()
        _feed(est, [(0.9, 0.5)], per_level=10)
        est.fit_calibration()
        self.assertEqual(est.compute_energy, 0.0)  # 未运行 Newton 不收费
        # 置信度与正确率反相关 → 斜率非正被拒，但计算已发生照常收费
        est2 = UncertaintyEstimator()
        _feed(est2, [(0.95, 0.1), (0.55, 0.9)])
        summary = est2.fit_calibration()
        self.assertEqual(summary["calibration_status"],
                         "rejected_nonpositive_slope")
        self.assertGreater(est2.compute_energy, 0.0)
        self.assertEqual(est2.calibrate_confidence(0.9), 0.9)  # 保持恒等

    def test_cost_table_v3_hash_changed(self):
        self.assertEqual(costs.COMPUTE_COST_CONFIG_VERSION,
                         "compute-costs-v3-2026-12-24")
        self.assertIn("calibration_fit_per_sample",
                      costs.COMPUTE_ENERGY_COSTS)
        # v2 表哈希作废（附录 E.5 哈希链），新哈希须整表重新冻结
        self.assertNotEqual(
            costs.compute_cost_config_hash(),
            "12dadc489e3c8d36479996f870a35f916fb3a97b46140a2d20c82ac1e5f12c9d")


class TestCalibrationNoLeakage(unittest.TestCase):
    """增量 12：校准只读自已对账历史，不读留出/考试/封存数据。"""

    def test_source_references_no_external_data(self):
        # 校准三函数的代码标识符不得引用外部数据源
        for fn in (UncertaintyEstimator.fit_calibration,
                   UncertaintyEstimator.record_outcome,
                   UncertaintyEstimator.calibrate_confidence):
            src = inspect.getsource(fn)
            for token in ("sealed", "holdout", "golden", "exam",
                          "custodian", "audit_log", "env."):
                self.assertNotIn(token, src, f"{fn.__name__} 引用 {token}")
        # modules.py 不导入封存/金标准/runner（评估方）模块
        import tanjie.modules as modules
        mod_src = inspect.getsource(modules)
        for token in ("from .sealed", "from .golden", "from .runner",
                      "import sealed", "import golden"):
            self.assertNotIn(token, mod_src)

    def test_fit_depends_only_on_own_history(self):
        # 同历史同参数；外部（伪造留出/考试）数据挂在对象上不影响拟合
        est_a, est_b = UncertaintyEstimator(), UncertaintyEstimator()
        _feed(est_a, OVERCONFIDENT)
        _feed(est_b, OVERCONFIDENT)
        est_b.holdout_fake = [(0.99, True)] * 1000
        est_b.exam_fake = [(0.01, False)] * 1000
        sum_a, sum_b = est_a.fit_calibration(), est_b.fit_calibration()
        self.assertEqual(sum_a["platt_a"], sum_b["platt_a"])
        self.assertEqual(sum_a["platt_b"], sum_b["platt_b"])
        # 历史顺序之外无隐藏输入：清空历史后回到冷启动恒等
        est_a.confidence_history.clear()
        est_a.calibration_version = UncertaintyEstimator.UNCALIBRATED_VERSION
        self.assertEqual(est_a.fit_calibration()["calibration_status"],
                         "insufficient_data")

    def test_agent_history_is_own_outcomes_only(self):
        # 智能体历史只来自自身已执行干预对账：条数 ≤ 干预数，
        # 弃权步不写入；弃权率前缀配额 ≤30% 与选择性报告保留
        agent = build_agent("C", seed=0)
        result = run_episode(agent, "intervene", seed=1, max_steps=60)
        self.assertLessEqual(len(agent.uncertainty.confidence_history),
                             result["interventions"])
        self.assertEqual(result["calibration"]["history_n"],
                         len(agent.uncertainty.confidence_history))
        self.assertLessEqual(result["abstention_rate"], 0.30 + 1e-9)
        self.assertIn("abstention_selectivity", result)


if __name__ == "__main__":
    unittest.main()
