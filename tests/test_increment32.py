"""增量 32：温度 γ 轨迹诊断脚本 stated case。

合成工件验证聚合口径（配对键、同题核对、未拟合计数、截尾均值、
重尾并列报告）；不读真实门 4 工件（839 MB 本地留存、未推送，
CI/第三方复现不依赖它）。
"""
import json
import os
import tempfile
import unittest

import diagnose_temperature as diag


def _episode(brier, gamma, abstention=0.0, state_hash="h"):
    return {
        "brier": brier,
        "abstention_rate": abstention,
        "initial_state_hash": state_hash,
        "calibration": {"temperature_gamma": gamma},
        # [原始置信度, 校准置信度, correct]：缺口 = 1.0 - 0.7
        "confidence_pairs": [[0.7, 0.85, True]],
    }


def _write_arm(directory, arm, seed, episodes_by_stage):
    data = {"master_seed": seed, "stage_results": episodes_by_stage}
    path = os.path.join(directory, f"{arm}-seed{seed}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh)


def _fixture(directory):
    # 每关 20 回合：gamma 恒 1.6（第 0 回合未拟合），
    # 配对差典型 -0.01、一个 +0.30 重尾离群。
    for arm, offset, gamma in (("C", 0.0, 1.6),
                               ("C-no-temperature", 0.01, None)):
        stages = {}
        for stage in diag.STAGES:
            episodes = []
            for index in range(20):
                brier = 0.10 + offset
                if arm == "C" and index == 19:
                    brier = 0.41  # 差 +0.30：均值被右尾拖正
                episodes.append(_episode(
                    brier,
                    None if index == 0 else gamma,
                    abstention=0.05 if (arm == "C" and index == 3) else 0.0,
                    state_hash=f"{stage}-{index}"))
            stages[stage] = episodes
        _write_arm(directory, arm, 101, stages)


class TestSummarize(unittest.TestCase):
    def test_trimmed_mean_resists_tail(self):
        values = [-0.01] * 19 + [0.30]
        summary = diag.summarize(values)
        self.assertEqual(summary["n"], 20)
        self.assertAlmostEqual(summary["median"], -0.01)
        self.assertGreater(summary["mean"], 0)  # 均值被右尾拖正
        self.assertAlmostEqual(summary["trimmed_mean_5pct"], -0.01)

    def test_empty_and_none(self):
        self.assertEqual(diag.summarize([None])["n"], 0)
        self.assertIsNone(diag.summarize([])["median"])

    def test_pearson(self):
        self.assertAlmostEqual(
            diag.pearson([1.0, 2.0, 3.0], [2.0, 4.0, 6.0]), 1.0)
        self.assertIsNone(diag.pearson([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]))


class TestDiagnose(unittest.TestCase):
    def test_fixture_report(self):
        with tempfile.TemporaryDirectory() as directory:
            _fixture(directory)
            report = diag.diagnose(directory)
        self.assertEqual(report["kind"], "post_hoc_diagnosis_not_evidence")
        self.assertEqual(report["seeds"], [101])
        gamma = report["gamma_by_stage_bucket"]["intervene"]["0-4"]
        self.assertEqual(gamma["unfitted_episodes"], 1)
        self.assertAlmostEqual(gamma["median"], 1.6)
        diff = report["paired_brier_diff_by_stage"]["intervene"]
        self.assertEqual(diff["wins"], 19)
        self.assertEqual(diff["tail_gt_0.05"], 1)
        self.assertGreater(diff["mean"], 0)
        self.assertLess(diff["trimmed_mean_5pct"], 0)
        gap = report["raw_underconfidence_gap_by_stage_bucket"][
            "intervene"]["0-4"]
        self.assertEqual(gap["n_pairs"], 5)
        self.assertAlmostEqual(gap["gap_accuracy_minus_raw"], 0.3)
        abstain = report["abstention_diff_by_stage"]["intervene"]
        self.assertEqual(abstain["nonzero_episodes"], 1)

    def test_missing_arm_is_loud(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                diag.diagnose(directory)

    def test_hash_mismatch_is_loud(self):
        with tempfile.TemporaryDirectory() as directory:
            _fixture(directory)
            path = os.path.join(directory, "C-no-temperature-seed101.json")
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
            data["stage_results"]["shift"][0]["initial_state_hash"] = "x"
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(data, fh)
            with self.assertRaises(ValueError):
                diag.diagnose(directory)


if __name__ == "__main__":
    unittest.main()
