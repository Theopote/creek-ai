"""BF01 实现（Mlin《BF01 实现规格》草案 v0.1，docs/bf01-spec.md）。

状态：规格为实现建议稿，[待冻结] 条目（种子层级汇总顺序、正态近似
似然、Cauchy 主先验 r=0.707、敏感性三档与 prior_sensitive 降级、
ROPE 次级定位、证据阈值与 TOST 冲突矩阵、有界指标不另设变换）
未经双方冻结前，结果只进内部验证报告，不得用于正式结论
（协议 11.4）。[冻结] 量：SESOI d=0.35、TOST 原始界
0.0525=0.35x0.15、清晰胜/不输/消融门槛（协议第 7 节）。

审查注记（实现方，2026-12-23）：
- sd_ref=0.15 是 Brier 配对差的先验量级假设（协议第 7 节），
  规格 §2 把它写成通用指标的标准化尺度；log loss/准确率/能耗等
  指标的配对差量级不同，逐指标 sd_ref 须在冻结时分别写明，
  本实现把 sd_ref 做成显式参数，默认 0.15 仅适用于 Brier 类分数。
- 规格 §4.2 的等距 Simpson 网格在 |delta_hat| 大、se 小时步长
  可能大于似然峰宽而漏峰；本实现改用带强制断点（0 与 delta_hat
  两峰邻域）的自适应 Simpson，锚点与规格 §8.2 一致。
- n_seeds>12 时照常计算（df=n-1）；<12 返回 insufficient_seeds。
"""
from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from typing import Mapping, Optional, Sequence

SESOI_D = 0.35
SD_REF_BRIER = 0.15
TOST_RAW_BOUND = SESOI_D * SD_REF_BRIER  # 0.0525，冻结
PRIOR_SCALE_MAIN = 0.707
SENSITIVITY_SCALES = (0.35, 0.707, 1.0)
MIN_SEEDS = 12

JOINT_VERDICT_TEMPLATES = {
    "equivalent_confirmed": "等效成立，且有主动证据支持零效应",
    "equivalent_tost_only": "等效成立（TOST 为主判据）；BF01 不确定，不削弱结论",
    "conflict_flag": "冲突：TOST 与 BF01 方向相反，暂停自动结论，人工裁决",
    "null_supported_not_equivalent": "支持零效应、未达 TOST 等效（不得简写为等效成立）",
    "inconclusive": "证据不足：既未证等效也未证效应，结论为未定",
    "effect_supported": "有效应方向的证据；是否构成胜/消融贡献回到 d 与 Holm 线判",
}


@dataclass(frozen=True)
class SeedEffectSummary:
    metric: str
    stage: str
    target: str
    baseline: str
    n_seeds: int
    delta_per_seed: tuple[float, ...]
    delta_hat: float
    se: float
    sd_ref: float = SD_REF_BRIER

    @property
    def t_stat(self) -> float:
        return self.delta_hat / self.se if self.se > 0 else float("nan")

    @property
    def df(self) -> int:
        return self.n_seeds - 1


def seed_effect_summary(
    episode_scores: Mapping[tuple[int, str, int], float],
    *,
    metric: str = "",
    stage: str = "",
    metric_higher_is_better: bool,
    target: str,
    baseline: str,
    sd_ref: float = SD_REF_BRIER,
) -> SeedEffectSummary:
    """种子层级汇总（规格 §2.2）：回合配对差 -> 种子内均值 -> /sd_ref。

    episode_scores 键 (seed, system, episode_idx)；调用方先按 stage
    切分。配对缺失（某回合只有一方分数）直接抛错，不静默丢弃——
    缺失处理走协议 11.3 上游规则，汇总层不另设口径。
    """
    if sd_ref <= 0:
        raise ValueError("sd_ref 必须为正")
    sign = 1.0 if metric_higher_is_better else -1.0
    seeds = sorted({s for (s, sys_, _e) in episode_scores
                    if sys_ in (target, baseline)})
    delta_per_seed: list[float] = []
    for seed in seeds:
        eps = sorted({e for (s, sys_, e) in episode_scores
                      if s == seed and sys_ in (target, baseline)})
        advs = []
        for ep in eps:
            kt, kb = (seed, target, ep), (seed, baseline, ep)
            if kt not in episode_scores or kb not in episode_scores:
                raise ValueError(
                    f"配对缺失：seed={seed} episode={ep} 只有一方分数")
            adv = (episode_scores[kt] - episode_scores[kb]) * sign
            if not math.isfinite(adv):
                raise ValueError(f"分数非有限：seed={seed} episode={ep}")
            advs.append(adv)
        if advs:
            delta_per_seed.append(statistics.mean(advs) / sd_ref)
    n = len(delta_per_seed)
    if n == 0:
        raise ValueError("无可用种子数据")
    delta_hat = statistics.mean(delta_per_seed)
    se = (statistics.stdev(delta_per_seed) / math.sqrt(n)) if n >= 2 else 0.0
    return SeedEffectSummary(metric, stage, target, baseline, n,
                             tuple(delta_per_seed), delta_hat, se, sd_ref)


def summary_from_seed_deltas(delta_per_seed: Sequence[float], *,
                             metric: str = "", stage: str = "",
                             target: str = "", baseline: str = "",
                             sd_ref: float = SD_REF_BRIER) -> SeedEffectSummary:
    """由已标准化的种子效应直接构造汇总（判定脚本/测试入口）。"""
    vals = tuple(float(v) for v in delta_per_seed)
    if not vals or any(not math.isfinite(v) for v in vals):
        raise ValueError("delta_per_seed 须非空且有限")
    n = len(vals)
    se = statistics.stdev(vals) / math.sqrt(n) if n >= 2 else 0.0
    return SeedEffectSummary(metric, stage, target, baseline, n, vals,
                             statistics.mean(vals), se, sd_ref)


# ---------- 数值积分：自适应 Simpson，强制断点覆盖两峰 ----------
def _adaptive_simpson(f, a: float, b: float, eps: float,
                      max_depth: int = 24) -> float:
    c = 0.5 * (a + b)
    fa, fb, fc = f(a), f(b), f(c)
    whole = (b - a) * (fa + 4.0 * fc + fb) / 6.0

    def recurse(a, b, eps, whole, fa, fb, fc, depth):
        c = 0.5 * (a + b)
        left_mid, right_mid = 0.5 * (a + c), 0.5 * (c + b)
        flm, frm = f(left_mid), f(right_mid)
        left = (c - a) * (fa + 4.0 * flm + fc) / 6.0
        right = (b - c) * (fc + 4.0 * frm + fb) / 6.0
        delta = left + right - whole
        if depth <= 0 or abs(delta) <= 15.0 * eps:
            return left + right + delta / 15.0
        return (recurse(a, c, eps / 2, left, fa, fc, flm, depth - 1)
                + recurse(c, b, eps / 2, right, fc, fb, frm, depth - 1))

    return recurse(a, b, eps, whole, fa, fb, fc, max_depth)


def _marginal_likelihood(delta_hat: float, se: float, prior_family: str,
                         scale: float, lo: Optional[float] = None,
                         hi: Optional[float] = None) -> float:
    """∫ φ(delta_hat; δ, se²) π(δ) dδ，区间默认截断覆盖两峰与尾部。"""
    L = max(10.0 * scale, abs(delta_hat) + 10.0 * se)
    a = -L if lo is None else lo
    b = L if hi is None else hi
    log_norm = -0.5 * math.log(2.0 * math.pi) - math.log(se)

    def integrand(x: float) -> float:
        log_phi = log_norm - 0.5 * ((delta_hat - x) / se) ** 2
        if prior_family == "cauchy":
            log_pi = (-math.log(math.pi) - math.log(scale)
                      - math.log1p((x / scale) ** 2))
        elif prior_family == "normal":
            log_pi = (-0.5 * math.log(2.0 * math.pi) - math.log(scale)
                      - 0.5 * (x / scale) ** 2)
        else:
            raise ValueError(f"未知先验族 {prior_family!r}")
        return math.exp(log_phi + log_pi)

    # 强制断点：先验峰 0 与似然峰 delta_hat 的邻域，防止窄峰被漏采
    points = {a, b, 0.0, delta_hat}
    for k in (-5, -2, -1, -0.5, 0.5, 1, 2, 5):
        points.add(k * scale)
        points.add(delta_hat + k * se)
    xs = sorted(x for x in points if a <= x <= b)
    # 容差按被积函数峰值量级缩放
    peak = max(integrand(x) for x in xs) if xs else 0.0
    eps_total = max(peak, 1e-300) * (b - a) * 1e-11
    total = 0.0
    for x0, x1 in zip(xs, xs[1:]):
        if x1 > x0:
            total += _adaptive_simpson(
                integrand, x0, x1, eps_total * (x1 - x0) / (b - a))
    return total


def _bf01_at_scale(delta_hat: float, se: float, prior_family: str,
                   scale: float) -> float:
    numer = math.exp(-0.5 * math.log(2.0 * math.pi) - math.log(se)
                     - 0.5 * (delta_hat / se) ** 2)
    denom = _marginal_likelihood(delta_hat, se, prior_family, scale)
    return numer / denom


def evidence_class(bf01: float) -> str:
    """证据分类阈值（规格 §6.2，待冻结）。"""
    if math.isnan(bf01):
        return "not_computed"
    if bf01 > 10.0:
        return "strong_null"
    if bf01 > 3.0:
        return "moderate_null"
    if bf01 >= 1.0 / 3.0:
        return "inconclusive"
    return "effect_supported"


@dataclass(frozen=True)
class BF01Result:
    bf01: float
    log_bf01: float
    prior_family: str
    prior_scale: float
    sensitivity: tuple[tuple[float, float], ...]
    prior_sensitive: bool
    rope_bf: Optional[float]
    evidence_class: str
    integration_warning: bool
    status: str  # ok | degenerate_se | insufficient_seeds
    delta_hat: float = float("nan")
    se: float = float("nan")
    n_seeds: int = 0


def bayes_factor_01(summary: SeedEffectSummary, *,
                    prior_family: str = "cauchy",
                    prior_scale: float = PRIOR_SCALE_MAIN,
                    sensitivity_scales: Sequence[float] = SENSITIVITY_SCALES,
                    rope_half_width: float = SESOI_D,
                    compute_rope: bool = True) -> BF01Result:
    """BF01 主计算（规格 §4-§5）。先验族正式判定只认 cauchy。"""
    if any(not math.isfinite(v) for v in summary.delta_per_seed) \
            or not math.isfinite(summary.delta_hat):
        raise ValueError("delta 含 NaN/inf，上游指标问题，不静默吞（规格 §7）")
    nan = float("nan")
    if summary.n_seeds < MIN_SEEDS:
        return BF01Result(nan, nan, prior_family, prior_scale, (), False,
                          None, "not_computed", False, "insufficient_seeds",
                          summary.delta_hat, summary.se, summary.n_seeds)
    if summary.se < 1e-12:
        return BF01Result(nan, nan, prior_family, prior_scale, (), False,
                          None, "not_computed", False, "degenerate_se",
                          summary.delta_hat, summary.se, summary.n_seeds)
    dh, se = summary.delta_hat, summary.se
    bf = _bf01_at_scale(dh, se, prior_family, prior_scale)
    sensitivity = tuple(
        (float(r), _bf01_at_scale(dh, se, prior_family, float(r)))
        for r in sensitivity_scales)
    # prior_sensitive：三档跨越判定阈值（证据类别不一致，规格 §5.1）
    classes = {evidence_class(v) for _r, v in sensitivity}
    # moderate/strong 同属 >3 触发侧，不算跨越判定线
    sides = {"null" if c in ("strong_null", "moderate_null") else c
             for c in classes}
    prior_sensitive = len(sides) > 1
    rope_bf = None
    if compute_rope:
        inside = _marginal_likelihood(dh, se, prior_family, prior_scale,
                                      -rope_half_width, rope_half_width)
        total = _marginal_likelihood(dh, se, prior_family, prior_scale)
        post_odds = inside / max(total - inside, 1e-300)
        if prior_family == "cauchy":
            p_in = (2.0 / math.pi) * math.atan(rope_half_width / prior_scale)
        else:
            p_in = math.erf(rope_half_width / (prior_scale * math.sqrt(2.0)))
        prior_odds = p_in / (1.0 - p_in)
        rope_bf = post_odds / prior_odds
    return BF01Result(bf, math.log(bf), prior_family, prior_scale,
                      sensitivity, prior_sensitive, rope_bf,
                      evidence_class(bf), False, "ok", dh, se,
                      summary.n_seeds)


def joint_verdict(tost_equivalent: bool, bf01: float) -> str:
    """TOST x BF01 冲突矩阵（规格 §6.3，待冻结）。返回枚举字符串。"""
    if math.isnan(bf01):
        return "inconclusive"
    if tost_equivalent:
        if bf01 > 3.0:
            return "equivalent_confirmed"
        if bf01 >= 1.0 / 3.0:
            return "equivalent_tost_only"
        return "conflict_flag"
    if bf01 > 3.0:
        return "null_supported_not_equivalent"
    if bf01 >= 1.0 / 3.0:
        return "inconclusive"
    return "effect_supported"
