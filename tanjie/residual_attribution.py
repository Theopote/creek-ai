"""O2 残差归因可辨识性（增量 44，有界段 4/15）——定义与判别设计。

问题（规格 9.7）：残差持续出现时，五类来源——感知错误
perception_error / 潜变量缺失 missing_variable / 因果边错误
wrong_causal_edge / 规则变更 rule_change / 传感器漂移
sensor_drift——能否在有限预算内被判别性干预区分？此前
StructuralPlasticity.diagnose 的后验是写死启发式
（missing_variable 恒 0.4、结论恒 missing_variable），不构成
归因证据。本模块把「可辨识」操作化为事前写死的判据与一张
预注册判别探针电池，阈值在 THRESHOLDS，未用任何试点/正式
数据拟合（先验线非校准线；依数据改动须记调参账并留痕）。

定义：一次归因「identified（在签名模型内可辨识）」当且仅当
四门全过，任一不过结论恒 undecided、不许挑最高者冒充结论：
1. 分离门（设计层）：五类来源两两之间，电池中至少一个探针
   的预期签名分布总变差 >= min_pairwise_tv。无分离探针的
   来源对在原理上不可辨，样本再多也不行。
2. 样本门：每个探针实际执行 >= min_per_probe 次，且总干预
   次数/总代价不超预算（max_probes / max_energy）。
3. 后验门：均匀先验下签名似然的后验最高者 >= min_posterior
   且领先第二名 >= min_margin。后验是签名模型相对量，
   签名分布未经故障注入校准前不作频率解释。
4. 嵌套零模型门（M6b/M6c 纪律）：最高来源的平均对数似然
   相对「无来源」零模型（每探针结果均匀分布，嵌套的更简单
   模型）改善 >= min_null_improvement nats/条。只赢其他
   来源、不赢零模型，说明签名模型整体失配，归因不采信。

判别探针电池（只用现有动作集 observe/push/lift/drop/
toggle/adjust_mass，不发明新接口；每探针结果为预注册的
定性类别原值，不事后合并）：
- repeat_observe：不干预重复观测同一物体，残差随时间形态
  （vanishing / stable / drifting / step_change）。
- same_action_repeat：同一动作在同类物体上重复，残差一致性
  （consistent / object_specific / time_varying）。
- proxy_variation：改变疑似潜变量代理（adjust_mass 改质量档
  / 增减邻居），残差是否随代理走
  （tracks_proxy / unchanged / tracks_neighbor_edge）。
- cross_object_transfer：同一动作换物体/换时段，残差跟谁走
  （follows_object / follows_rule_context /
  follows_sensor_channel）。

预期签名 SIGNATURES 是事前假设（定性机制推导，见
docs/o2-residual-attribution.md），不是实测频率。O2 由此从
「未定义」推进到「已定义、设计可机检」，不关闭：关闭须
故障注入验证（在 env 中逐类注入五类来源、实测签名与
归因准确率/校准），有界段内未做；diagnose 启发式后验
照旧带失配警告、不得作判定依据，结构提交仍只认沙盒
留出验证。本模块不改变任何预测/提交路径。
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from typing import Optional

CAUSES = ("perception_error", "missing_variable", "wrong_causal_edge",
          "rule_change", "sensor_drift")

IDENTIFIED = "identified"
UNDECIDED = "undecided"

# 归因判定顺序与判别干预要求（增量 45，Mlin 审查并入，事前
# 写死；改顺序/改要求 = 改定义，须留痕、依数据改动计调参）：
# 顺序不可事后重排——先登记与冻结、再完整执行电池、最后按
# 门序判定；不许边跑边看后验提前停（自适应停会引入选择
# 偏差），不许挑门过（四门全评、reasons 按门序）。
DECISION_ORDER = (
    "1_register_residual_source_intervention_only",
    "2_freeze_causes_signatures_thresholds_before_probes",
    "3_execute_full_battery_in_fixed_probe_order_no_peeking",
    "4_gate_separation",
    "5_gate_sample_and_budget",
    "6_gate_nested_null",
    "7_gate_posterior_and_margin",
    "8_conclusion_identified_only_if_all_gates_pass",
    "9_structure_commit_separate_sandbox_never_by_attribution_alone",
)
# 电池固定执行序（记录序列须按此分块、不可交错重排）
BATTERY_ORDER = ("repeat_observe", "same_action_repeat",
                 "proxy_variation", "cross_object_transfer")
DISCRIMINATING_INTERVENTION_REQUIREMENTS = {
    "trigger_source": (
        "残差触发只认 intervention 来源（S10 诊断先行，"
        "观察残差只登记不触发归因/提交）"),
    "freeze_before_probes": (
        "五类来源、签名、阈值、探针类别在执行前冻结；"
        "见结果后改签名/阈值/类别属定义变更并计调参"),
    "battery_order": list(BATTERY_ORDER),
    "complete_battery_before_evaluation": (
        "四探针每探针>=4 次全部执行完才评估后验；"
        "不自适应选探针、不提前停、不边跑边判"),
    "budget": "总探针<=24 次、总代价<=100（THRESHOLDS）",
    "record_provenance": (
        "每条记录须带非空 context（回合/时段原值不合并）；"
        "无 context 记录不作判别证据"),
    "gate_order": ["separation", "sample_and_budget",
                   "nested_null", "posterior_and_margin"],
    "conclusion_rule": (
        "四门全过才 identified；任一不过恒 undecided，"
        "不挑后验最高者冒充结论"),
    "commit_rule": (
        "归因结论本身永不直接提交结构；提交仍须干预证据"
        "沙盒留出验证（增量 45 证据来源门）"),
    "status": "prior_not_calibrated",
}


@dataclass(frozen=True)
class Thresholds:
    """事前写死的判定阈值（先验线，未经数据拟合/校准）。"""

    min_pairwise_tv: float = 0.50     # 来源对至少一探针签名分离
    min_per_probe: int = 4            # 每探针最少实际执行次数
    max_probes: int = 24              # 判别干预总次数预算
    max_energy: float = 100.0         # 判别干预总代价预算
    min_posterior: float = 0.80       # 后验最高者下限
    min_margin: float = 0.30          # 最高领先第二名下限
    min_null_improvement: float = 0.10  # 相对零模型 nats/条
    likelihood_floor: float = 0.02     # 签名似然地板（防零概率否决）


THRESHOLDS = Thresholds()

# 探针电池：id -> (动作形态, 单次代价, 结果类别全集)
PROBES = {
    "repeat_observe": {
        "action": "observe 同一物体重复观测，不干预",
        "cost": 1.0,
        "outcomes": ("vanishing", "stable", "drifting", "step_change"),
    },
    "same_action_repeat": {
        "action": "push 同类物体同方向重复（同 context 类）",
        "cost": 5.0,
        "outcomes": ("consistent", "object_specific", "time_varying"),
    },
    "proxy_variation": {
        "action": "adjust_mass 改质量档 / lift 移走邻居后重复原动作",
        "cost": 6.0,
        "outcomes": ("tracks_proxy", "unchanged",
                     "tracks_neighbor_edge"),
    },
    "cross_object_transfer": {
        "action": "同一动作换物体与换时段各重复",
        "cost": 5.0,
        "outcomes": ("follows_object", "follows_rule_context",
                     "follows_sensor_channel"),
    },
}

# 预期签名：cause -> probe -> outcome 概率（事前假设，未校准）。
# 推导：感知错误是单次读数噪声（重复观测消失、换物体不跟随）；
# 潜变量缺失使残差稳定且随潜变量代理走、跟物体走；边错误使
# 残差随邻居/边结构走、跟规则 context 走；规则变更是时点
# 阶跃（观测阶跃、同动作随时间变、跟规则 context）；传感器
# 漂移是单调漂移（观测漂移、跟传感器通道不跟物体）。
SIGNATURES = {
    "perception_error": {
        "repeat_observe": {"vanishing": 0.70, "stable": 0.10,
                           "drifting": 0.10, "step_change": 0.10},
        "same_action_repeat": {"consistent": 0.15,
                               "object_specific": 0.35,
                               "time_varying": 0.50},
        "proxy_variation": {"tracks_proxy": 0.10, "unchanged": 0.80,
                            "tracks_neighbor_edge": 0.10},
        "cross_object_transfer": {"follows_object": 0.15,
                                  "follows_rule_context": 0.15,
                                  "follows_sensor_channel": 0.70},
    },
    "missing_variable": {
        "repeat_observe": {"vanishing": 0.05, "stable": 0.80,
                           "drifting": 0.05, "step_change": 0.10},
        "same_action_repeat": {"consistent": 0.45,
                               "object_specific": 0.45,
                               "time_varying": 0.10},
        "proxy_variation": {"tracks_proxy": 0.75, "unchanged": 0.15,
                            "tracks_neighbor_edge": 0.10},
        "cross_object_transfer": {"follows_object": 0.75,
                                  "follows_rule_context": 0.15,
                                  "follows_sensor_channel": 0.10},
    },
    "wrong_causal_edge": {
        "repeat_observe": {"vanishing": 0.05, "stable": 0.75,
                           "drifting": 0.10, "step_change": 0.10},
        "same_action_repeat": {"consistent": 0.70,
                               "object_specific": 0.20,
                               "time_varying": 0.10},
        "proxy_variation": {"tracks_proxy": 0.10, "unchanged": 0.15,
                            "tracks_neighbor_edge": 0.75},
        "cross_object_transfer": {"follows_object": 0.15,
                                  "follows_rule_context": 0.75,
                                  "follows_sensor_channel": 0.10},
    },
    "rule_change": {
        "repeat_observe": {"vanishing": 0.05, "stable": 0.15,
                           "drifting": 0.10, "step_change": 0.70},
        "same_action_repeat": {"consistent": 0.15,
                               "object_specific": 0.10,
                               "time_varying": 0.75},
        "proxy_variation": {"tracks_proxy": 0.10, "unchanged": 0.75,
                            "tracks_neighbor_edge": 0.15},
        "cross_object_transfer": {"follows_object": 0.10,
                                  "follows_rule_context": 0.80,
                                  "follows_sensor_channel": 0.10},
    },
    "sensor_drift": {
        "repeat_observe": {"vanishing": 0.05, "stable": 0.10,
                           "drifting": 0.75, "step_change": 0.10},
        "same_action_repeat": {"consistent": 0.20,
                               "object_specific": 0.15,
                               "time_varying": 0.65},
        "proxy_variation": {"tracks_proxy": 0.10, "unchanged": 0.80,
                            "tracks_neighbor_edge": 0.10},
        "cross_object_transfer": {"follows_object": 0.10,
                                  "follows_rule_context": 0.10,
                                  "follows_sensor_channel": 0.80},
    },
}


@dataclass
class ProbeRecord:
    """一次实际执行的判别探针及其预注册类别结果。"""

    probe_id: str
    outcome: str
    context: str = ""  # 回合/时段标识，原值不合并


def _tv(a: dict, b: dict) -> float:
    keys = set(a) | set(b)
    return 0.5 * sum(abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in keys)


def pairwise_separation(signatures: dict = SIGNATURES) -> dict:
    """每对来源在电池中的最大签名分离（TV）与达成探针。"""
    out = {}
    for c1, c2 in combinations(CAUSES, 2):
        best_probe, best_tv = None, -1.0
        for probe_id in PROBES:
            tv = _tv(signatures[c1][probe_id],
                     signatures[c2][probe_id])
            if tv > best_tv:
                best_probe, best_tv = probe_id, tv
        out[f"{c1}|{c2}"] = {"max_tv": best_tv, "probe": best_probe}
    return out


def design_battery(thresholds: Thresholds = THRESHOLDS) -> dict:
    """预注册电池设计报告：分离覆盖、最小样本总代价、预算核对。"""
    separation = pairwise_separation()
    inseparable = [pair for pair, v in separation.items()
                   if v["max_tv"] < thresholds.min_pairwise_tv]
    min_cost = sum(p["cost"] for p in PROBES.values()) \
        * thresholds.min_per_probe
    min_probes = len(PROBES) * thresholds.min_per_probe
    return {
        "probes": {pid: {"action": p["action"], "cost": p["cost"],
                         "outcomes": list(p["outcomes"])}
                   for pid, p in PROBES.items()},
        "pairwise_separation": separation,
        "inseparable_pairs": inseparable,
        "min_probes_total": min_probes,
        "min_energy_total": min_cost,
        "within_budget": (min_probes <= thresholds.max_probes
                          and min_cost <= thresholds.max_energy),
        "decision_order": list(DECISION_ORDER),
        "discriminating_intervention_requirements":
            DISCRIMINATING_INTERVENTION_REQUIREMENTS,
        "thresholds": {
            "min_pairwise_tv": thresholds.min_pairwise_tv,
            "min_per_probe": thresholds.min_per_probe,
            "max_probes": thresholds.max_probes,
            "max_energy": thresholds.max_energy,
            "min_posterior": thresholds.min_posterior,
            "min_margin": thresholds.min_margin,
            "min_null_improvement": thresholds.min_null_improvement,
            "status": "prior_not_calibrated",
        },
    }


def evaluate_attribution(records: list[ProbeRecord],
                         thresholds: Thresholds = THRESHOLDS) -> dict:
    """四门判定：全过才 identified，否则 undecided 并具名原因。

    未知 probe_id/outcome 类别直接抛错（预注册类别外结果
    不静默归类）；后验为签名模型相对量，未校准。
    """
    counts = Counter()
    total_cost = 0.0
    order_index = {pid: i for i, pid in enumerate(BATTERY_ORDER)}
    seen_order: list[int] = []
    missing_context = 0
    for r in records:
        if r.probe_id in order_index:
            seen_order.append(order_index[r.probe_id])
        if not r.context:
            missing_context += 1
        if r.probe_id not in PROBES:
            raise ValueError(f"未预注册探针: {r.probe_id}")
        if r.outcome not in PROBES[r.probe_id]["outcomes"]:
            raise ValueError(
                f"探针 {r.probe_id} 结果类别未预注册: {r.outcome}")
        counts[r.probe_id] += 1
        total_cost += PROBES[r.probe_id]["cost"]

    # 门序事前写死（增量 45）：分离 -> 样本/预算（含记录
    # provenance 与电池执行序）-> 嵌套零模型 -> 后验/边际。
    # 四门全评，reasons 按此序；不因前门失败跳过后门呈现。
    reasons: list[str] = []
    separation = pairwise_separation()
    inseparable = [pair for pair, v in separation.items()
                   if v["max_tv"] < thresholds.min_pairwise_tv]
    if inseparable:
        reasons.append(f"分离门: 来源对不可辨 {inseparable}")
    short = [pid for pid in PROBES
             if counts[pid] < thresholds.min_per_probe]
    if short:
        reasons.append(
            f"样本门: 探针样本不足 {short} "
            f"(每探针>={thresholds.min_per_probe})")
    if len(records) > thresholds.max_probes:
        reasons.append(
            f"预算门: 探针次数 {len(records)} > {thresholds.max_probes}")
    if total_cost > thresholds.max_energy:
        reasons.append(
            f"预算门: 总代价 {total_cost} > {thresholds.max_energy}")
    if missing_context:
        reasons.append(
            f"样本门: {missing_context} 条记录缺 context，"
            "无 provenance 不作判别证据")
    if seen_order != sorted(seen_order):
        reasons.append(
            "样本门: 记录未按电池固定执行序 "
            f"{list(BATTERY_ORDER)} 分块，顺序事前写死不可重排")

    # 签名似然（均匀先验、似然地板）与嵌套零模型（均匀结果）。
    loglik = {c: 0.0 for c in CAUSES}
    null_loglik = 0.0
    for r in records:
        for c in CAUSES:
            p = SIGNATURES[c][r.probe_id][r.outcome]
            loglik[c] += math.log(max(p, thresholds.likelihood_floor))
        null_loglik += math.log(1.0 / len(PROBES[r.probe_id]["outcomes"]))
    posterior: dict[str, float] = {}
    top: Optional[str] = None
    margin = 0.0
    null_improvement = None
    if records:
        peak = max(loglik.values())
        weights = {c: math.exp(v - peak) for c, v in loglik.items()}
        total = sum(weights.values())
        posterior = {c: w / total for c, w in weights.items()}
        ranked = sorted(posterior.items(), key=lambda kv: -kv[1])
        top, margin = ranked[0][0], ranked[0][1] - ranked[1][1]
        null_improvement = (loglik[top] - null_loglik) / len(records)
        # 门序：嵌套零模型在后验之前（增量 45 写死）——签名
        # 模型整体失配时先报失配，不让后验高低抢先定性。
        if null_improvement < thresholds.min_null_improvement:
            reasons.append(
                f"嵌套零模型门: 改善 {null_improvement:.3f} nats/条 "
                f"< {thresholds.min_null_improvement}，签名模型"
                "整体失配不采信")
        if posterior[top] < thresholds.min_posterior:
            reasons.append(
                f"后验门: 最高 {top}={posterior[top]:.3f} < "
                f"{thresholds.min_posterior}")
        if margin < thresholds.min_margin:
            reasons.append(
                f"后验门: 领先边际 {margin:.3f} < "
                f"{thresholds.min_margin}")
    else:
        reasons.append("样本门: 无探针记录")

    identified = not reasons
    return {
        "status": IDENTIFIED if identified else UNDECIDED,
        "conclusion": top if identified else UNDECIDED,
        "posterior": posterior,
        "top_candidate": top,
        "margin": margin,
        "null_improvement_per_record": null_improvement,
        "counts_per_probe": {pid: counts[pid] for pid in PROBES},
        "total_probes": len(records),
        "total_cost": total_cost,
        "inseparable_pairs": inseparable,
        "reasons": reasons,
        "decision_order": list(DECISION_ORDER),
        "gate_order": ["separation", "sample_and_budget",
                       "nested_null", "posterior_and_margin"],
        "calibration_status": "signature_prior_not_calibrated",
        "note": ("identified 只表示在预注册签名模型内四门全过；"
                 "签名未经故障注入校准，后验不得作频率解释，"
                 "O2 未关闭"),
    }


def audit_current_diagnose() -> dict:
    """审计现行 diagnose 启发式：无探针记录，归因不可辨识。"""
    result = evaluate_attribution([])
    return {
        "current_diagnose": "heuristic_fixed_posterior",
        "probe_records": 0,
        "status": result["status"],
        "conclusion_allowed": False,
        "reasons": result["reasons"],
        "note": ("现行 diagnose 后验写死、结论恒 missing_variable，"
                 "无判别探针证据；按本定义恒 undecided，"
                 "不得作判定依据"),
    }
