"""分层统计模型、功效模拟与协变量分层分析（协议 v1.1 第 6、7 节、11.2）。

纯标准库实现。设计取舍（如实标注，不冒充完整混合模型软件）：

1. 分层模型：配对差异 diff[s][i] = mu + u_s + e_si，
   u_s ~ N(0, tau^2) 为 master seed 随机效应，回合 i 嵌套于种子 s。
   方差成分用单因素随机效应 ANOVA 矩估计（非 REML/ML，无迭代优化），
   总体均值 mu 用随机效应逆方差加权（GLS 等价形式）估计，
   标准误取模型方差与 Hartung-Knapp 方差的较大者（modified HK），
   检验用自由度 S-1 的 t 分布（S 为种子数），小 S 时比正态近似保守。
   另提供两阶段层级 bootstrap（先重抽种子、再在种子内重抽回合）
   的百分位区间，可复现（固定 seed）。
2. 功效模拟：按同一分层模型生成数据（总方差标准化为 1，
   tau^2=ICC，回合残差可带 AR(1) 自相关 rho，模拟关间携带），
   用同一检验程序判定拒绝，蒙特卡洛估计功效。不同效应量共用
   同一批基础随机数（common random numbers），功效对效应量单调。
   这只是功效计算，不跑正式仿真、不产生框架结论。
3. 协变量分层：以 distinct_type_count 为主协变量分层（协议 2.3），
   层内做分层模型配对分析，层间逆方差合并，并报告与未调整
   （crude）估计的对照及层间异质性 Q。Shannon 熵、有效类型数
   2^H、diversity_index 都是 distinct 与类型计数的确定性变换，
   不作为独立证据重复计入（见 README）。

假设与局限：
- 正态随机效应/残差假设；配对差异重尾时 t 检验与 bootstrap
  百分位区间均为近似，S 很小（如协议现行 5）时 bootstrap 区间粗糙，
  应以 t 区间为主、bootstrap 为旁证。
- 矩估计 tau^2 截断于 0，S 小时方差成分估计本身噪声大；
  ICC 报告值不可当作精确测量。
- 功效模拟的 ICC、rho 是假设值而非实测（协议 11.2 要求附敏感性
  分析）；功效为单终点未校正 alpha，Holm 校正后实际功效更低。
- 分层合并为固定效应逆方差合并，假设各 distinct 层真实效应相同；
  Q 显著时应报告分层效应本身而非只报合并值。
- diff 符号约定由调用方负责（本仓库 Brier 场景约定
  diff = 基线 - C，正值表示 C 更好）。
"""
from __future__ import annotations

import math
import random
import statistics
from functools import lru_cache
from typing import Iterable, Optional, Sequence

# 功效模拟默认假设（协议 11.2：假设值，须附敏感性分析，非实测）
DEFAULT_ICC = 0.10        # master seed 间方差占总方差比例
DEFAULT_RHO = 0.2         # 同种子内回合残差 AR(1) 自相关（关间携带）
DEFAULT_ALPHA = 0.05


# ---------- 分布工具（纯标准库：不完全 beta / gamma） ----------

def _betacf(a: float, b: float, x: float) -> float:
    """不完全 beta 连分式（Numerical Recipes betacf）。"""
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < 1e-300:
        d = 1e-300
    d = 1.0 / d
    h = d
    for m in range(1, 201):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-300:
            d = 1e-300
        c = 1.0 + aa / c
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-300:
            d = 1e-300
        c = 1.0 + aa / c
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 3e-14:
            break
    return h


def _regularized_beta(x: float, a: float, b: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                  + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _t_sf(t: float, df: float) -> float:
    """Student t 生存函数 P(T > t)，t>=0。"""
    x = df / (df + t * t)
    return 0.5 * _regularized_beta(x, df / 2.0, 0.5)


@lru_cache(maxsize=None)
def _t_critical(df: int, alpha: float) -> float:
    """双侧 t 临界值 t_{1-alpha/2, df}，二分求解（缓存）。"""
    lo, hi = 0.0, 100.0
    for _ in range(80):
        mid = (lo + hi) / 2.0
        if 2.0 * _t_sf(mid, df) > alpha:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def _chi2_sf(x: float, df: int) -> float:
    """卡方生存函数（不完全 gamma 级数/连分式）。"""
    if x <= 0.0:
        return 1.0
    a = df / 2.0
    xx = x / 2.0
    if xx < a + 1.0:
        # 级数求 P(a, xx)，sf = 1 - P
        ap = a
        term = 1.0 / a
        total = term
        for _ in range(500):
            ap += 1.0
            term *= xx / ap
            total += term
            if abs(term) < abs(total) * 1e-14:
                break
        p = total * math.exp(-xx + a * math.log(xx) - math.lgamma(a))
        return max(0.0, 1.0 - p)
    # 连分式求 Q(a, xx)
    tiny = 1e-300
    b = xx + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b if b != 0 else 1.0 / tiny
    h = d
    for i in range(1, 500):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    q = math.exp(-xx + a * math.log(xx) - math.lgamma(a)) * h
    return min(1.0, max(0.0, q))


# ---------- 1. 分层模型配对差异分析 ----------

def _hierarchical_core(groups: list[list[float]]) -> dict:
    """随机效应核心估计（无 bootstrap），groups 为按种子分组的配对差异。"""
    groups = [g for g in groups if g]
    s = len(groups)
    if s == 0:
        raise ValueError("至少需要一个 master seed 的配对差异")
    ns = [len(g) for g in groups]
    n_total = sum(ns)
    means = [sum(g) / len(g) for g in groups]
    notes: list[str] = []

    if s == 1:
        # 单种子：tau 不可辨识，退化为种子内分析并明示
        sigma2 = statistics.variance(groups[0]) if ns[0] > 1 else 0.0
        tau2 = 0.0
        notes.append("仅 1 个 master seed：种子间方差不可辨识，"
                     "结果只代表该种子内回合，不可外推")
        mu = means[0]
        se = math.sqrt(sigma2 / ns[0]) if ns[0] else float("nan")
        df = max(1, ns[0] - 1)
    elif n_total == s:
        # 每种子仅 1 回合：tau 与 sigma 不可分离
        total_var = statistics.variance(means)
        tau2, sigma2 = total_var, 0.0
        notes.append("每种子仅 1 回合：种子间/回合间方差不可分离，"
                     "全部计入 tau^2")
        mu = statistics.fmean(means)
        se = math.sqrt(total_var / s)
        df = s - 1
    else:
        grand = sum(n * m for n, m in zip(ns, means)) / n_total
        ssw = sum(sum(x * x for x in g) - n * m * m
                  for g, n, m in zip(groups, ns, means))
        sigma2 = ssw / (n_total - s)
        ssb = sum(n * (m - grand) ** 2 for n, m in zip(ns, means))
        msb = ssb / (s - 1)
        n0 = (n_total - sum(n * n for n in ns) / n_total) / (s - 1)
        tau2 = max(0.0, (msb - sigma2) / n0) if n0 > 0 else 0.0
        weights = [1.0 / (tau2 + sigma2 / n) for n in ns]
        w_sum = sum(weights)
        mu = sum(w * m for w, m in zip(weights, means)) / w_sum
        var_model = 1.0 / w_sum
        # Hartung-Knapp 方差（modified：不小于模型方差）
        q_hk = sum(w * (m - mu) ** 2
                   for w, m in zip(weights, means)) / (s - 1)
        var_hk = q_hk / w_sum
        se = math.sqrt(max(var_model, var_hk))
        df = s - 1

    if se == 0.0 or math.isnan(se):
        t_stat = 0.0 if mu == 0.0 else math.copysign(float("inf"), mu)
        p_value = 1.0 if mu == 0.0 else 0.0
    else:
        t_stat = mu / se
        p_value = min(1.0, 2.0 * _t_sf(abs(t_stat), df))
    total_sd = math.sqrt(tau2 + sigma2)
    return {
        "estimate": mu,
        "se": se,
        "t": t_stat,
        "df": df,
        "p_value": p_value,
        "n_seeds": s,
        "n_episodes": n_total,
        "episodes_per_seed": ns,
        "seed_means": means,
        "tau2": tau2,
        "sigma2": sigma2,
        "icc": tau2 / (tau2 + sigma2) if (tau2 + sigma2) > 0 else 0.0,
        "effect_d": mu / total_sd if total_sd > 0 else 0.0,
        "notes": notes,
    }


def _hierarchical_resample_indices(
        group_sizes: Sequence[int],
        rng: random.Random) -> list[list[tuple[int, int]]]:
    """两阶段层级 bootstrap 的一次重抽索引：先有放回重抽 S 个种子，
    再在每个被抽种子内有放回重抽其回合数个回合。返回
    [[(种子下标, 回合下标), ...], ...]，每组同属一个种子。
    多系统配对保持的关键：同一份索引须同时施加于全部系统
    （见 paired_systems_bootstrap），各系统独立重抽会破坏同题配对。"""
    s = len(group_sizes)
    indices = []
    for _ in range(s):
        seed_idx = rng.randrange(s)
        n = group_sizes[seed_idx]
        indices.append([(seed_idx, rng.randrange(n))
                        for _ in range(n)])
    return indices


def hierarchical_paired_analysis(
        diffs_by_seed: Sequence[Sequence[float]],
        alpha: float = DEFAULT_ALPHA,
        bootstrap_resamples: int = 2000,
        bootstrap_seed: int = 0) -> dict:
    """分层模型配对差异分析（协议第 6 节聚合、10.4、11.2）。

    diffs_by_seed[s] 为 master seed s 下各回合的配对差异
    （约定 diff = 基线 - C，正值表示 C 更好，符号由调用方负责）。
    返回随机效应估计、t 检验（df=S-1）、方差成分、ICC、效应量 d
    （以总标准差 sqrt(tau^2+sigma^2) 为分母），以及两阶段层级
    bootstrap 百分位区间（bootstrap_resamples=0 时跳过）。
    假设与局限见模块 docstring。
    """
    groups = [[float(x) for x in g if not math.isnan(x)]
              for g in diffs_by_seed]
    groups = [g for g in groups if g]
    core = _hierarchical_core(groups)
    crit = _t_critical(core["df"], alpha)
    result = {
        **core,
        "alpha": alpha,
        "ci_t": (core["estimate"] - crit * core["se"],
                 core["estimate"] + crit * core["se"]),
        "method": ("random-effects (method-of-moments tau^2, "
                   "modified Hartung-Knapp SE, t df=S-1)"),
        "assumptions": ("diff = mu + u_seed + e_episode，正态随机效应；"
                        "回合嵌套于 master seed；见 stats 模块 docstring 局限"),
    }
    if bootstrap_resamples > 0 and core["n_seeds"] >= 2:
        rng = random.Random(bootstrap_seed)
        s = len(groups)
        estimates = []
        sizes = [len(g) for g in groups]
        for _ in range(bootstrap_resamples):
            # diff 本身是同题配对差，重抽 diff 即保持配对；
            # 先抽种子、再抽种子内回合（两阶段，见索引函数）
            indices = _hierarchical_resample_indices(sizes, rng)
            resampled = [[groups[si][ei] for si, ei in group]
                         for group in indices]
            estimates.append(_hierarchical_core(resampled)["estimate"])
        estimates.sort()
        lo = estimates[int((alpha / 2) * bootstrap_resamples)]
        hi = estimates[min(bootstrap_resamples - 1,
                           int((1 - alpha / 2) * bootstrap_resamples))]
        result["ci_bootstrap"] = (lo, hi)
        result["bootstrap_resamples"] = bootstrap_resamples
        result["bootstrap_seed"] = bootstrap_seed
        if s < 10:
            result["notes"] = core["notes"] + [
                f"种子数 S={s} 较小，层级 bootstrap 区间粗糙，"
                "以 t 区间为主"]
    else:
        result["ci_bootstrap"] = None
    return result


def paired_systems_bootstrap(
        scores_by_system: dict[str, Sequence[Sequence[float]]],
        reference: Optional[str] = None,
        alpha: float = DEFAULT_ALPHA,
        bootstrap_resamples: int = 2000,
        bootstrap_seed: int = 0) -> dict:
    """八系统同题配对的联合层级 bootstrap（协议 5.1 同题、6 节聚合）。

    scores_by_system[系统][种子][回合] 为各系统在同一批
    （种子, 回合）同题上的分数；各系统种子数与每种子回合数必须
    完全一致，不一致抛 ValueError（不静默截断/对齐）。
    每次重抽只生成一份两阶段索引（先抽种子、再抽种子内回合），
    同时施加于全部系统，故系统间配对在每个 bootstrap 样本内保持；
    各系统独立重抽会把同题难度方差误计入系统间差异，禁止。
    返回每系统分层模型估计的百分位区间，以及相对 reference 的
    配对差 diff = reference - 系统 的区间（分数越低越好如 Brier 时
    正值表示该系统更好；符号解释由调用方负责）。
    reference 缺省取字典首个系统。"""
    if not scores_by_system:
        raise ValueError("scores_by_system 为空")
    systems = list(scores_by_system)
    reference = reference if reference is not None else systems[0]
    if reference not in scores_by_system:
        raise ValueError(f"reference {reference!r} 不在系统中")
    cleaned: dict[str, list[list[float]]] = {}
    shape: Optional[list[int]] = None
    for name in systems:
        groups = [[float(x) for x in g] for g in scores_by_system[name]]
        if not groups or any(not g for g in groups):
            raise ValueError(f"系统 {name} 存在空种子组")
        if any(math.isnan(x) for g in groups for x in g):
            raise ValueError(f"系统 {name} 含 NaN，须先按协议缺失口径处理")
        sizes = [len(g) for g in groups]
        if shape is None:
            shape = sizes
        elif sizes != shape:
            raise ValueError(
                f"系统 {name} 形状 {sizes} 与首系统 {shape} 不一致，"
                "同题配对要求种子/回合结构完全相同")
        cleaned[name] = groups
    assert shape is not None
    rng = random.Random(bootstrap_seed)
    estimates: dict[str, list[float]] = {name: [] for name in systems}
    diffs: dict[str, list[float]] = {name: [] for name in systems
                                     if name != reference}
    for _ in range(bootstrap_resamples):
        indices = _hierarchical_resample_indices(shape, rng)
        drawn: dict[str, float] = {}
        for name in systems:
            groups = cleaned[name]
            resampled = [[groups[si][ei] for si, ei in group]
                         for group in indices]
            drawn[name] = _hierarchical_core(resampled)["estimate"]
            estimates[name].append(drawn[name])
        for name in diffs:
            diffs[name].append(drawn[reference] - drawn[name])

    def _ci(values: list[float]) -> tuple[float, float]:
        ordered = sorted(values)
        lo = ordered[int((alpha / 2) * len(ordered))]
        hi = ordered[min(len(ordered) - 1,
                         int((1 - alpha / 2) * len(ordered)))]
        return (lo, hi)

    return {
        "reference": reference,
        "alpha": alpha,
        "bootstrap_resamples": bootstrap_resamples,
        "bootstrap_seed": bootstrap_seed,
        "n_seeds": len(shape),
        "episodes_per_seed": shape,
        "pairing": ("同一份两阶段索引（先种子后回合）同时施加于"
                    "全部系统，同题配对保持"),
        "systems": {name: {"estimate": _hierarchical_core(
                               cleaned[name])["estimate"],
                           "ci_bootstrap": _ci(estimates[name])}
                    for name in systems},
        "diff_vs_reference": {
            name: {"estimate": (_hierarchical_core(cleaned[reference])
                                ["estimate"]
                                - _hierarchical_core(cleaned[name])
                                ["estimate"]),
                   "ci_bootstrap": _ci(values)}
            for name, values in diffs.items()},
    }


# ---------- 2. 功效模拟（协议 11.2） ----------

def _simulate_base_datasets(n_seeds: int, episodes_per_seed: int,
                            icc: float, rho: float, reps: int,
                            rng: random.Random) -> list[list[list[float]]]:
    """生成零均值基础数据（总方差=1）：u_s 方差 icc，
    回合残差方差 1-icc 且 AR(1) 自相关 rho。效应量以平移加入，
    故不同效应共用同一批基础数据（common random numbers）。"""
    sd_u = math.sqrt(icc)
    sd_e = math.sqrt(1.0 - icc)
    innov_sd = sd_e * math.sqrt(max(0.0, 1.0 - rho * rho))
    gauss = rng.gauss
    datasets = []
    for _ in range(reps):
        groups = []
        for _ in range(n_seeds):
            u = gauss(0.0, sd_u) if sd_u > 0 else 0.0
            e = gauss(0.0, sd_e)
            group = [u + e]
            for _ in range(episodes_per_seed - 1):
                e = rho * e + gauss(0.0, innov_sd)
                group.append(u + e)
            groups.append(group)
        datasets.append(groups)
    return datasets


def _rejects_at_effect(core: dict, effect_d: float, alpha: float) -> bool:
    """零均值基础数据平移 effect_d 后是否拒绝（平移不变性，见上）。"""
    if core["se"] == 0.0 or math.isnan(core["se"]):
        return (core["estimate"] + effect_d) != 0.0
    t_stat = abs(core["estimate"] + effect_d) / core["se"]
    return 2.0 * _t_sf(t_stat, core["df"]) < alpha


def simulate_power(n_seeds: int, episodes_per_seed: int,
                   effect_d: float, icc: float = DEFAULT_ICC,
                   rho: float = DEFAULT_RHO,
                   alpha: float = DEFAULT_ALPHA,
                   reps: int = 1000, seed: int = 0) -> dict:
    """单个规模下的功效（蒙特卡洛）。effect_d 以总标准差为单位
    （与 hierarchical_paired_analysis 的 effect_d 同口径）。
    effect_d=0 时返回即假阳性率。"""
    rng = random.Random(seed)
    datasets = _simulate_base_datasets(n_seeds, episodes_per_seed,
                                       icc, rho, reps, rng)
    # 平移不变性：全体加常数只平移 mu，方差成分与 se 不变，
    # 故核心每数据集只算一次，效应量解析判定（与逐个平移等价）
    rejects = sum(1 for groups in datasets
                  if _rejects_at_effect(_hierarchical_core(groups),
                                        effect_d, alpha))
    power = rejects / reps
    return {
        "n_seeds": n_seeds,
        "episodes_per_seed": episodes_per_seed,
        "effect_d": effect_d,
        "icc": icc, "rho": rho, "alpha": alpha, "reps": reps,
        "power": power,
        "mc_se": math.sqrt(power * (1 - power) / reps),
    }


def power_table(seed_counts: Sequence[int] = (5, 8, 10, 12, 15, 20),
                episode_counts: Sequence[int] = (10, 20, 30, 50),
                effect_sizes: Sequence[float] = (0.35, 0.5),
                icc: float = DEFAULT_ICC, rho: float = DEFAULT_RHO,
                alpha: float = DEFAULT_ALPHA,
                reps: int = 1000, seed: int = 0) -> list[dict]:
    """功效表：种子数 × 每种子回合数 × 效应量（协议 11.2 附录格式）。

    同一规模下各效应量共用基础随机数，功效对效应量单调不减。
    假设：ICC/rho 为假设值（默认 0.10/0.2），正式使用须附
    ICC、rho 敏感性行；功效为单终点未校正 alpha，Holm 后更低。
    """
    rows: list[dict] = []
    for n_seeds in seed_counts:
        for episodes in episode_counts:
            rng = random.Random(
                f"tanjie-power-{seed}-{n_seeds}-{episodes}")
            datasets = _simulate_base_datasets(
                n_seeds, episodes, icc, rho, reps, rng)
            cores = [_hierarchical_core(groups) for groups in datasets]
            for effect_d in effect_sizes:
                rejects = sum(1 for core in cores
                              if _rejects_at_effect(core, effect_d, alpha))
                power = rejects / reps
                rows.append({
                    "n_seeds": n_seeds,
                    "episodes_per_seed": episodes,
                    "total_episodes": n_seeds * episodes,
                    "effect_d": effect_d,
                    "icc": icc, "rho": rho, "alpha": alpha,
                    "reps": reps, "power": power,
                    "mc_se": math.sqrt(power * (1 - power) / reps),
                })
    return rows


def recommend_scale(target_power: float = 0.8, effect_d: float = 0.35,
                    seed_counts: Sequence[int] = (5, 8, 10, 12, 15, 20, 25, 30),
                    episode_counts: Sequence[int] = (10, 20, 30, 50),
                    icc: float = DEFAULT_ICC, rho: float = DEFAULT_RHO,
                    alpha: float = DEFAULT_ALPHA,
                    reps: int = 1000, seed: int = 0) -> dict:
    """默认规模建议：在网格内找达到 target_power 的最小总回合数配置
    （同总回合数时优先种子更多者——种子间方差靠加回合消不掉）。
    网格内无配置达标时如实返回 recommendation=None 并附全表，
    不外推。另附 protocol_shaped_recommendation：每种子回合数
    >=30（协议现行每关规模）时种子数最少的达标配置——总回合数
    最小化会偏向多子少回合，但每加一个种子是全流程重跑，
    成本结构不同，两个口径并列报告。建议只是功效计算结果，
    正式规模仍须按协议边界确认。"""
    rows = power_table(seed_counts, episode_counts, (effect_d,),
                       icc=icc, rho=rho, alpha=alpha, reps=reps, seed=seed)
    eligible = [r for r in rows if r["power"] >= target_power]
    recommendation: Optional[dict] = None
    if eligible:
        recommendation = min(
            eligible,
            key=lambda r: (r["total_episodes"], -r["n_seeds"]))
    shaped = [r for r in eligible if r["episodes_per_seed"] >= 30]
    protocol_shaped = (min(shaped, key=lambda r: (r["n_seeds"],
                                                  r["episodes_per_seed"]))
                       if shaped else None)
    return {
        "protocol_shaped_recommendation": protocol_shaped,
        "target_power": target_power,
        "effect_d": effect_d,
        "icc": icc, "rho": rho, "alpha": alpha, "reps": reps,
        "recommendation": recommendation,
        "table": rows,
        "note": ("ICC/rho 为假设值须附敏感性；单终点未校正 alpha，"
                 "Holm 校正后功效更低；种子数不足时加回合收益递减"
                 "（tau^2/S 为方差下限）"),
    }


# ---------- 3. distinct_type_count 分层比较（协议 2.3 协变量进分析） ----------

def stratified_paired_analysis(
        records: Iterable[dict],
        alpha: float = DEFAULT_ALPHA,
        bootstrap_resamples: int = 1000,
        bootstrap_seed: int = 0) -> dict:
    """按 distinct_type_count 分层的配对差异比较 + 合并估计。

    records 每项须含 master_seed、diff、distinct_type_count
    （回合级；diff 约定同 hierarchical_paired_analysis）。
    层内：分层模型（种子随机效应）。层间：逆方差固定效应合并，
    并报告 Cochran Q 异质性与未按 distinct 调整的 crude 估计对照。
    distinct 为主协变量；熵/有效类型数是其确定性变换，
    不作独立证据（README 同注）。
    """
    by_stratum: dict[int, dict[object, list[float]]] = {}
    crude_by_seed: dict[object, list[float]] = {}
    for rec in records:
        distinct = int(rec["distinct_type_count"])
        diff = float(rec["diff"])
        if math.isnan(diff):
            continue
        by_stratum.setdefault(distinct, {}).setdefault(
            rec["master_seed"], []).append(diff)
        crude_by_seed.setdefault(rec["master_seed"], []).append(diff)
    if not by_stratum:
        raise ValueError("无可用记录（diff 全为 NaN 或 records 为空）")

    strata: dict[int, dict] = {}
    for distinct in sorted(by_stratum):
        groups = list(by_stratum[distinct].values())
        strata[distinct] = hierarchical_paired_analysis(
            groups, alpha=alpha,
            bootstrap_resamples=bootstrap_resamples,
            bootstrap_seed=bootstrap_seed + distinct)

    # 逆方差合并（固定效应）；零方差层以极小方差计入并在 notes 明示
    weights: dict[int, float] = {}
    notes: list[str] = []
    for distinct, res in strata.items():
        var = res["se"] ** 2
        if var <= 0:
            var = 1e-12
            notes.append(f"distinct={distinct} 层标准误为 0，"
                         "合并权重以方差下限 1e-12 计")
        weights[distinct] = 1.0 / var
    w_sum = sum(weights.values())
    pooled = sum(weights[d] * strata[d]["estimate"]
                 for d in strata) / w_sum
    pooled_se = math.sqrt(1.0 / w_sum)
    # 正态近似 p/CI（层间合并；层内已用 t，此处明示近似）
    z = pooled / pooled_se if pooled_se > 0 else 0.0
    p_pooled = math.erfc(abs(z) / math.sqrt(2.0))
    z_crit = 1.959963984540054 if alpha == 0.05 else None
    ci_pooled = ((pooled - z_crit * pooled_se,
                  pooled + z_crit * pooled_se)
                 if z_crit is not None else None)

    if len(strata) > 1:
        q_stat = sum(weights[d] * (strata[d]["estimate"] - pooled) ** 2
                     for d in strata)
        q_df = len(strata) - 1
        q_p = _chi2_sf(q_stat, q_df)
    else:
        q_stat, q_df, q_p = 0.0, 0, 1.0
        notes.append("仅一个 distinct 层，合并估计即该层估计，"
                     "无层间异质性可检")

    crude = hierarchical_paired_analysis(
        list(crude_by_seed.values()), alpha=alpha,
        bootstrap_resamples=bootstrap_resamples,
        bootstrap_seed=bootstrap_seed)
    return {
        "strata": strata,
        "stratum_weights": {d: weights[d] / w_sum for d in strata},
        "pooled_estimate": pooled,
        "pooled_se": pooled_se,
        "pooled_z": z,
        "pooled_p_value": p_pooled,
        "pooled_ci_normal_approx": ci_pooled,
        "heterogeneity_Q": q_stat,
        "heterogeneity_df": q_df,
        "heterogeneity_p": q_p,
        "crude": crude,
        "alpha": alpha,
        "covariate_note": ("distinct_type_count 为主协变量；Shannon 熵、"
                           "有效类型数 2^H、diversity_index 为确定性变换，"
                           "不作独立证据"),
        "notes": notes,
    }
