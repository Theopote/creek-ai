#!/usr/bin/env python3
"""温度校准 γ 轨迹诊断（增量 32，2026-12-25）。

只读分析已留档的门 4 内部扩大试点工件（artifacts/gate4-2026-12-24/，
种子 101-108 已隔离记账、永不进正式集），回答门 4 报告 §5/§6
预写的待诊断问题：温度校准均值贡献仅干预关为负，是 γ 随历史
积累衰减、迁移/变天分布漂移下 γ 过锐化，还是别的机制？

纪律：
- 本脚本不新跑任何回合、不调参、不改判读标准；输出是事后诊断
  （post-hoc），不是新的内部验证证据，更不是正式判定。
- 配对键为 (master_seed, stage, episode_index)；两臂同题以
  initial_state_hash 逐回合核对，不一致即报错不静默对齐。
- γ 取每回合结束时 calibration.temperature_gamma（回合内每
  10 条历史重拟合，回合末值是该回合轨迹的末端快照，非回合
  平均；未拟合回合 gamma=None 明示计数，不填充）。
- 均值对重尾敏感：同时报告中位数、5% 双侧截尾均值与尾部计数，
  三者并列，不挑好看者作结论。
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import statistics
import sys

STAGES = ("intervene", "transfer", "shift")
BUCKETS = ((0, 4), (5, 9), (10, 14), (15, 19))


def quantile(sorted_values, p):
    """最近秩分位数（与诊断报告口径一致，n 小时不插值假装精确）。"""
    if not sorted_values:
        return None
    idx = min(len(sorted_values) - 1, int(p * len(sorted_values)))
    return sorted_values[idx]


def trimmed_mean(values, proportion=0.05):
    """双侧截尾均值：各截 proportion 比例后取均值；样本太小返回 None。"""
    if not values:
        return None
    ordered = sorted(values)
    cut = int(len(ordered) * proportion)
    core = ordered[cut:len(ordered) - cut] if cut else ordered
    if not core:
        return None
    return statistics.mean(core)


def summarize(values):
    """一组数值的并列摘要：n/中位/均值/截尾均值/分位/极值。"""
    clean = [v for v in values if v is not None]
    if not clean:
        return {"n": 0, "median": None, "mean": None,
                "trimmed_mean_5pct": None, "q10": None, "q90": None,
                "min": None, "max": None}
    ordered = sorted(clean)
    return {
        "n": len(clean),
        "median": statistics.median(clean),
        "mean": statistics.mean(clean),
        "trimmed_mean_5pct": trimmed_mean(clean),
        "q10": quantile(ordered, 0.10),
        "q90": quantile(ordered, 0.90),
        "min": ordered[0],
        "max": ordered[-1],
    }


def pearson(xs, ys):
    if len(xs) != len(ys) or len(xs) < 3:
        return None
    mx, my = statistics.mean(xs), statistics.mean(ys)
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx <= 0 or vy <= 0:
        return None
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return cov / math.sqrt(vx * vy)


def load_arm(artifacts_dir, arm):
    """读一臂全部种子工件，返回 {(seed, stage, episode): episode_dict}。

    缺文件/缺关卡直接抛错：诊断不许在残缺工件上静默出数。
    """
    paths = sorted(glob.glob(os.path.join(
        artifacts_dir, f"{arm}-seed*.json")))
    if not paths:
        raise FileNotFoundError(
            f"工件缺失：{artifacts_dir} 下无 {arm}-seed*.json")
    out = {}
    for path in paths:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        seed = data["master_seed"]
        for stage in STAGES:
            episodes = data["stage_results"][stage]
            for index, episode in enumerate(episodes):
                key = (seed, stage, index)
                if key in out:
                    raise ValueError(f"配对键重复：{key}（{path}）")
                out[key] = episode
    return out


def diagnose(artifacts_dir, full_arm="C", ablated_arm="C-no-temperature"):
    full = load_arm(artifacts_dir, full_arm)
    ablated = load_arm(artifacts_dir, ablated_arm)
    if set(full) != set(ablated):
        raise ValueError(
            "两臂配对键不一致："
            f"仅 {full_arm} 有 {sorted(set(full) - set(ablated))[:5]}，"
            f"仅 {ablated_arm} 有 {sorted(set(ablated) - set(full))[:5]}")

    report = {
        "kind": "post_hoc_diagnosis_not_evidence",
        "artifacts_dir": artifacts_dir,
        "full_arm": full_arm,
        "ablated_arm": ablated_arm,
        "seeds": sorted({k[0] for k in full}),
        "gamma_by_stage_bucket": {},
        "paired_brier_diff_by_stage_bucket": {},
        "paired_brier_diff_by_stage": {},
        "gamma_diff_correlation_by_stage": {},
        "abstention_diff_by_stage": {},
        "raw_underconfidence_gap_by_stage_bucket": {},
    }
    for stage in STAGES:
        keys = sorted(k for k in full if k[1] == stage)
        for key in keys:
            if (full[key]["initial_state_hash"]
                    != ablated[key]["initial_state_hash"]):
                raise ValueError(f"同题核对失败：{key} 初始状态哈希不一致")
        gammas, diffs = [], []
        for key in keys:
            gamma = full[key]["calibration"].get("temperature_gamma")
            diff = full[key]["brier"] - ablated[key]["brier"]
            if gamma is not None:
                gammas.append(gamma)
                diffs.append(diff)
        report["gamma_diff_correlation_by_stage"][stage] = pearson(
            gammas, diffs)
        abstain = [full[k]["abstention_rate"]
                   - ablated[k]["abstention_rate"] for k in keys]
        report["abstention_diff_by_stage"][stage] = {
            **summarize(abstain),
            "nonzero_episodes": sum(1 for v in abstain if abs(v) > 1e-9),
        }
        all_diffs = [full[k]["brier"] - ablated[k]["brier"] for k in keys]
        report["paired_brier_diff_by_stage"][stage] = {
            **summarize(all_diffs),
            "wins": sum(1 for d in all_diffs if d < 0),
            "near_zero_abs_lt_0.001": sum(
                1 for d in all_diffs if abs(d) < 0.001),
            "tail_gt_0.05": sum(1 for d in all_diffs if d > 0.05),
            "tail_lt_minus_0.05": sum(1 for d in all_diffs if d < -0.05),
        }
        for lo, hi in BUCKETS:
            bucket_keys = [k for k in keys if lo <= k[2] <= hi]
            label = f"{lo}-{hi}"
            bucket_gammas = [
                full[k]["calibration"].get("temperature_gamma")
                for k in bucket_keys]
            report["gamma_by_stage_bucket"].setdefault(stage, {})[label] = {
                **summarize(bucket_gammas),
                "unfitted_episodes": sum(
                    1 for g in bucket_gammas if g is None),
            }
            # 原始欠自信缺口 = 准确率 - 原始置信度均值（池化
            # confidence_pairs 的 [原始, 校准, correct]）：γ 拟合
            # 吃全历史，若缺口随回合位置衰减而 γ 不动，即陈旧
            # 锐化。校准后置信度均值并列，看是否过冲。
            pairs = [pair for k in bucket_keys
                     for pair in full[k].get("confidence_pairs", [])]
            if pairs:
                accuracy = statistics.mean(
                    1.0 if pair[2] else 0.0 for pair in pairs)
                raw_conf = statistics.mean(pair[0] for pair in pairs)
                cal_conf = statistics.mean(pair[1] for pair in pairs)
                gap = {"n_pairs": len(pairs), "accuracy": accuracy,
                       "raw_confidence_mean": raw_conf,
                       "gap_accuracy_minus_raw": accuracy - raw_conf,
                       "calibrated_confidence_mean": cal_conf}
            else:
                gap = {"n_pairs": 0, "accuracy": None,
                       "raw_confidence_mean": None,
                       "gap_accuracy_minus_raw": None,
                       "calibrated_confidence_mean": None}
            report["raw_underconfidence_gap_by_stage_bucket"].setdefault(
                stage, {})[label] = gap
            bucket_diffs = [full[k]["brier"] - ablated[k]["brier"]
                            for k in bucket_keys]
            report["paired_brier_diff_by_stage_bucket"].setdefault(
                stage, {})[label] = {
                    **summarize(bucket_diffs),
                    "wins": sum(1 for d in bucket_diffs if d < 0),
                }
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "artifacts_dir", nargs="?",
        default=os.path.join("artifacts", "gate4-2026-12-24"))
    args = parser.parse_args(argv)
    try:
        report = diagnose(args.artifacts_dir)
    except (FileNotFoundError, ValueError, KeyError) as exc:
        print(f"诊断中止：{exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
