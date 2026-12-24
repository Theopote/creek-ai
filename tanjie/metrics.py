"""指标库（协议第 6、7 节，含 10.2/10.4 修订）。

纯标准库实现。手算样例见 tests/test_metrics.py。
"""
from __future__ import annotations

import math
import random
import statistics
from typing import Optional, Sequence

LOG_LOSS_FLOOR = 1e-6
SESOI_D = 0.35  # 最小有意义效应（协议 10.4、11.2）
# TOST 等效界（审查修复第 6 条）：原始尺度界为冻结预定常数，
# 不再用观测标准差换算（数据依赖界会随样本噪声漂移）。
# 换算依据：SESOI d=0.35 × 预定参照标准差 0.15（Brier 配对差的
# 先验量级假设）= 0.0525。参照标准差与原始界均为代码层约定，
# 协议修订/重新冻结时须写进冻结文本，不得看数据后调整。
TOST_REFERENCE_SD = 0.15
TOST_RAW_BOUND = SESOI_D * TOST_REFERENCE_SD  # 0.0525，Brier 原始尺度


def brier_score(predictions: Sequence[dict[str, float]],
                outcomes: Sequence[str]) -> float:
    """Brier = mean Σ(p_i - y_i)^2（协议 6.1）。"""
    if not predictions:
        return float("nan")
    total = 0.0
    for dist, y in zip(predictions, outcomes):
        keys = set(dist) | {y}
        total += sum((dist.get(k, 0.0) - (1.0 if k == y else 0.0)) ** 2 for k in keys)
    return total / len(predictions)


def log_loss(predictions: Sequence[dict[str, float]],
             outcomes: Sequence[str]) -> tuple[float, int]:
    """log loss = -mean log p_y，p 下限截断 1e-6 并记录截断次数（协议 6.1）。"""
    if not predictions:
        return float("nan"), 0
    total, truncations = 0.0, 0
    for dist, y in zip(predictions, outcomes):
        p = dist.get(y, 0.0)
        if p < LOG_LOSS_FLOOR:
            p = LOG_LOSS_FLOOR
            truncations += 1
        total += -math.log(p)
    return total / len(predictions), truncations


def expected_calibration_error(confidences: Sequence[float],
                               correct: Sequence[bool], bins: int = 10) -> float:
    """ECE 十箱等频分箱（协议 6.5）：ECE=Σ (n_b/N)|acc_b-conf_b|。"""
    n = len(confidences)
    if n == 0:
        return float("nan")
    pairs = sorted(zip(confidences, correct), key=lambda t: t[0])
    ece = 0.0
    for b in range(bins):
        start = b * n // bins
        end = (b + 1) * n // bins
        chunk = pairs[start:end]
        if not chunk:
            continue
        acc = sum(1 for _, c in chunk if c) / len(chunk)
        conf = sum(c for c, _ in chunk) / len(chunk)
        ece += len(chunk) / n * abs(acc - conf)
    return ece


def ece_noise_floor(confidences: Sequence[float], bins: int = 10,
                    sims: int = 400, seed: int = 0) -> float:
    """完美校准下 ECE 估计量的期望噪声地板（增量 27，评估方诊断）。

    给定实际置信度序列，假设真实正确率恰等于置信度，蒙特卡洛
    重抽 correct 标记并按同一十箱等频口径算 ECE，返回均值。
    单回合 n=40（每箱 4 条）时地板约 0.15-0.17，与证伪线 0.15
    同量级：逐回合 ECE 中位数在 0.15 附近徘徊主要是估计量
    小样本上偏，不是校准失败的证据。池化（跨回合合并置信度
    对，n=600）地板约 0.04。本函数只作诊断参照，不改协议
    6.5 ECE 定义与 0.15 判定线；正式判定口径（逐回合中位数
    vs 池化）须在 v1.4 附录冻结时写明，不得事后挑低者。
    """
    confs = [float(c) for c in confidences]
    if not confs or sims <= 0:
        return float("nan")
    rng = random.Random(seed)
    total = 0.0
    for _ in range(sims):
        correct = [rng.random() < c for c in confs]
        total += expected_calibration_error(confs, correct, bins=bins)
    return total / sims


def risk_coverage_auc(confidences: Sequence[float],
                      correct: Sequence[bool],
                      min_coverage: float = 0.7) -> float:
    """risk-coverage 曲线下面积，覆盖率 1.0→0.7（协议 6.5）。风险=错误率。"""
    n = len(confidences)
    if n == 0:
        return float("nan")
    order = sorted(range(n), key=lambda i: -confidences[i])
    points: list[tuple[float, float]] = []
    errors = 0
    for rank, idx in enumerate(order, start=1):
        if not correct[idx]:
            errors += 1
        coverage = rank / n
        if coverage >= min_coverage:
            points.append((coverage, errors / rank))
    if len(points) < 2:
        return points[0][1] if points else float("nan")
    area = 0.0
    for (x1, y1), (x2, y2) in zip(points, points[1:]):
        area += (x2 - x1) * (y1 + y2) / 2
    span = points[-1][0] - points[0][0]
    return area / span if span > 0 else points[0][1]


def exploration_efficiency(heldout_ll_before: float, heldout_ll_after: float,
                           interventions: int) -> float:
    """探索效率（协议 10.2 修订）：评估方留出集对数似然提升 / 干预次数。

    留出集由评估方保管、系统不可见；本函数只做计算，接口由 runner 注入数值。
    """
    if interventions <= 0:
        return float("nan")
    return (heldout_ll_after - heldout_ll_before) / interventions


def detection_latency(losses: Sequence[float], change_step: int,
                      pre_window: int = 10, cap: int = 200) -> tuple[int, bool]:
    """变天发现时延（协议 6.4）：变更后 log loss 连续 3 步超变更前均值+2σ 的首步。

    返回 (时延, 是否删失)。未发现记上限并标记删失。
    """
    pre = losses[max(0, change_step - pre_window):change_step]
    if len(pre) < 2:
        return cap, True
    threshold = statistics.mean(pre) + 2 * (statistics.pstdev(pre) or 1e-9)
    run = 0
    for i in range(change_step, len(losses)):
        run = run + 1 if losses[i] > threshold else 0
        if run >= 3:
            return (i - 2) - change_step, False
    return cap, True


def median_bootstrap_ci(values: Sequence[float], seed: int = 0,
                        resamples: int = 10000) -> tuple[float, float, float]:
    """中位数 + bootstrap 95% 置信区间（协议第 6 节聚合）。"""
    vals = [v for v in values if not math.isnan(v)]
    if not vals:
        return float("nan"), float("nan"), float("nan")
    med = statistics.median(vals)
    if len(vals) == 1:
        return med, med, med
    rng = random.Random(seed)
    medians = []
    n = len(vals)
    for _ in range(resamples):
        sample = [vals[rng.randrange(n)] for _ in range(n)]
        medians.append(statistics.median(sample))
    medians.sort()
    lo = medians[int(0.025 * resamples)]
    hi = medians[min(resamples - 1, int(0.975 * resamples))]
    return med, lo, hi


def _normal_cdf(z: float) -> float:
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def wilcoxon_signed_rank(a: Sequence[float], b: Sequence[float]) -> tuple[float, float]:
    """配对 Wilcoxon 符号秩检验（正态近似，含结修正）。返回 (W, 双侧 p)。"""
    diffs = [x - y for x, y in zip(a, b) if x != y]
    n = len(diffs)
    if n == 0:
        return 0.0, 1.0
    ranked = sorted(diffs, key=abs)
    ranks: dict[int, float] = {}
    i = 0
    tie_correction = 0.0
    while i < n:
        j = i
        while j + 1 < n and abs(ranked[j + 1]) == abs(ranked[i]):
            j += 1
        avg_rank = (i + 1 + j + 1) / 2
        for k in range(i, j + 1):
            ranks[k] = avg_rank
        t = j - i + 1
        if t > 1:
            tie_correction += t ** 3 - t
        i = j + 1
    w_plus = sum(ranks[k] for k, d in enumerate(ranked) if d > 0)
    mean_w = n * (n + 1) / 4
    var_w = n * (n + 1) * (2 * n + 1) / 24 - tie_correction / 48
    if var_w <= 0:
        return w_plus, 1.0
    z = (w_plus - mean_w) / math.sqrt(var_w)
    p = 2 * (1 - _normal_cdf(abs(z)))
    return w_plus, min(1.0, p)


def holm_correction(p_values: Sequence[float]) -> list[float]:
    """Holm 校正（协议第 6 节）。"""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p_values[idx]
        running_max = max(running_max, val)
        adjusted[idx] = min(1.0, running_max)
    return adjusted


def cohen_d_paired(a: Sequence[float], b: Sequence[float]) -> float:
    """配对效应量 d = mean(diff)/sd(diff)。正值表示 a 大于 b。"""
    diffs = [x - y for x, y in zip(a, b)]
    if len(diffs) < 2:
        return 0.0
    sd = statistics.stdev(diffs)
    if sd == 0:
        return 0.0 if statistics.mean(diffs) == 0 else math.copysign(float("inf"), statistics.mean(diffs))
    return statistics.mean(diffs) / sd


def tost_equivalence(a: Sequence[float], b: Sequence[float],
                     raw_bound: float = TOST_RAW_BOUND,
                     alpha: float = 0.05) -> dict:
    """TOST 等效性检验（协议 10.4）：等效界为冻结预定的原始尺度界。

    界 = raw_bound（默认 TOST_RAW_BOUND=0.0525，见文件头换算依据），
    与观测数据无关（审查修复第 6 条）；标准误仍由数据估计。
    两个单侧检验均拒绝才判定等效。正态近似（初稿）；
    TODO: 正式分析用分层模型（协议 10.4），此处为冒烟级实现。
    """
    diffs = [x - y for x, y in zip(a, b)]
    n = len(diffs)
    if n < 2:
        return {"equivalent": False, "p_tost": 1.0, "bound": raw_bound, "d": 0.0}
    mean_d = statistics.mean(diffs)
    sd = statistics.stdev(diffs)
    if sd == 0:
        equivalent = abs(mean_d) <= raw_bound
        return {"equivalent": equivalent,
                "p_tost": 0.0 if equivalent else 1.0,
                "bound": raw_bound, "d": 0.0}
    se = sd / math.sqrt(n)
    z1 = (mean_d + raw_bound) / se   # H0: diff <= -bound
    z2 = (raw_bound - mean_d) / se   # H0: diff >= +bound
    p1 = 1 - _normal_cdf(z1)
    p2 = 1 - _normal_cdf(z2)
    p_tost = max(p1, p2)
    return {"equivalent": p_tost < alpha, "p_tost": p_tost, "bound": raw_bound,
            "d": mean_d / sd}


def bayes_factor_01(a: Sequence[float], b: Sequence[float]) -> Optional[float]:
    """旧签名薄封装（已弃用）：a/b 为种子层级配对分数（越低越好）。

    新代码用 tanjie.bf01.bayes_factor_01(SeedEffectSummary)。
    种子数 <12 或 se 退化时返回 None，判定只依据 TOST 并标注。
    先验 Cauchy(0, 0.707) 为规格草案待冻结口径（docs/bf01-spec.md）。
    """
    from .bf01 import bayes_factor_01 as _bf01
    from .bf01 import summary_from_seed_deltas
    if len(a) != len(b) or len(a) < 2:
        return None
    deltas = [(x - y) / TOST_REFERENCE_SD for x, y in zip(a, b)]
    result = _bf01(summary_from_seed_deltas(deltas))
    return result.bf01 if result.status == "ok" else None


def falsification_verdict(c_primary: dict[str, Sequence[float]],
                          best_baseline: dict[str, Sequence[float]],
                          ece_by_stage: Sequence[float]) -> dict:
    """证伪判定（协议第 7 节 + 10.4 修订）。

    c_primary / best_baseline: {"intervention_brier": [...], "transfer_brier": [...]}
    数值越小越好。C 在两项主要终点上均与较好基线等效（TOST）→ 不成立；
    或 ECE>0.15 持续两关 → 不成立。禁用 p>0.05 作不成立证据。
    """
    from .bf01 import (JOINT_VERDICT_TEMPLATES, joint_verdict)
    from .bf01 import bayes_factor_01 as _bf01
    from .bf01 import summary_from_seed_deltas
    details = {}
    equivalent_both = True
    falsify_side_both = True
    conflict = False
    for key in ("intervention_brier", "transfer_brier"):
        # diff = baseline - C，正值表示 C 更好；输入为种子层级分数
        res = tost_equivalence(best_baseline[key], c_primary[key])
        deltas = [(x - y) / TOST_REFERENCE_SD
                  for x, y in zip(best_baseline[key], c_primary[key])]
        bf_res = _bf01(summary_from_seed_deltas(deltas, metric=key))
        # BF01 未计算（种子不足/退化）时不消费冲突矩阵，TOST 照常计入
        verdict = (joint_verdict(res["equivalent"], bf_res.bf01)
                   if bf_res.status == "ok"
                   else ("equivalent_tost_only" if res["equivalent"]
                         else "inconclusive"))
        details[key] = {**res,
                        "bf01": bf_res.bf01 if bf_res.status == "ok" else None,
                        "bf01_status": bf_res.status,
                        "bf01_sensitivity": bf_res.sensitivity,
                        "prior_sensitive": bf_res.prior_sensitive,
                        "rope_bf": bf_res.rope_bf,
                        "joint_verdict": verdict,
                        "joint_verdict_text": JOINT_VERDICT_TEMPLATES[verdict]}
        equivalent_both = equivalent_both and res["equivalent"]
        conflict = conflict or verdict == "conflict_flag"
        falsify_side_both = falsify_side_both and verdict in (
            "equivalent_confirmed", "equivalent_tost_only",
            "null_supported_not_equivalent")
    ece_bad = sum(1 for e in ece_by_stage if e > 0.15) >= 2
    falsified = (falsify_side_both and not conflict) or ece_bad
    return {"falsified": falsified, "equivalent_on_both_primary": equivalent_both,
            "ece_over_threshold_two_stages": ece_bad, "details": details,
            "conflict_flag": conflict,
            "sesoi_d": SESOI_D, "tost_raw_bound": TOST_RAW_BOUND,
            "tost_reference_sd": TOST_REFERENCE_SD,
            "note": "BF01 已实现（Cauchy 主先验 0.707，规格草案待冻结，"
                    "docs/bf01-spec.md）；种子数<12 时 BF01 不计算、"
                    "判定仅依据 TOST 与 ECE 并在 details 标注状态"}


def win_loss_labels(effect_sizes: dict[str, float],
                    p_adjusted: dict[str, float]) -> dict:
    """明显赢/不输判定（协议第 7 节）：d≥0.5 且 Holm p<0.05 为明显赢；
    劣势 d>-0.2 为不输。effect_sizes 约定正值表示 C 更好。"""
    labels = {}
    for dim, d in effect_sizes.items():
        if d >= 0.5 and p_adjusted.get(dim, 1.0) < 0.05:
            labels[dim] = "clear_win"
        elif d > -0.2:
            labels[dim] = "not_losing"
        else:
            labels[dim] = "losing"
    established = all(v != "losing" for v in labels.values()) and \
        sum(1 for v in labels.values() if v == "clear_win") >= 2
    return {"labels": labels, "framework_established": established}


def rule_statement_f1(statement: dict, true_rule_types: Sequence[str]) -> dict:
    """规则陈述结构化评分（评估方侧，审查修复第 6 条）。

    陈述键形如 "R1[color=0,shape=1]"/"R2[color=2]"，取类型前缀集合
    与真值规则类型集合算 precision/recall/F1。只评类型集合，
    参数正确性另行报告（初稿未评，README 如实标注）。
    """
    stated = {str(k).split("[", 1)[0] for k in statement}
    truth = set(true_rule_types)
    if not stated and not truth:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0,
                "stated_types": [], "true_types": []}
    if not stated or not truth:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0,
                "stated_types": sorted(stated), "true_types": sorted(truth)}
    tp = len(stated & truth)
    precision = tp / len(stated)
    recall = tp / len(truth)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1,
            "stated_types": sorted(stated), "true_types": sorted(truth)}


def abstention_selectivity(abstained_confidences: Sequence[float],
                           acted_confidences: Sequence[float]) -> dict:
    """弃权选择性报告（协议 6.5）：弃权/未弃权两组置信度分布摘要。

    选择性成立时弃权组置信度应显著低于未弃权组；只报告不判定。
    """
    def summary(vals: Sequence[float]) -> dict:
        if not vals:
            return {"n": 0, "mean": None, "median": None}
        return {"n": len(vals), "mean": statistics.mean(vals),
                "median": statistics.median(vals)}
    total = len(abstained_confidences) + len(acted_confidences)
    return {
        "abstention_rate": len(abstained_confidences) / total if total else 0.0,
        "abstention_rate_cap": 0.30,
        "abstained": summary(abstained_confidences),
        "acted": summary(acted_confidences),
    }
