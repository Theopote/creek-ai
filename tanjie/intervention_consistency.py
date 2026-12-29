"""O3 干预一致性测试（增量 38，规格 9.4/9.7）——定义与门控审计。

问题：潜状态到因果变量的映射，凭什么允许进入 SCM 参与 do-演算？
本模块把「干预一致性」操作化为三个子测试，阈值事前写死在
THRESHOLDS（代码层约定，正式使用前须进协议冻结；阈值未用任何
试点/正式数据拟合，合成 stated case 只验证机制按设计运行）：

1. manipulability（可操纵性）：变量有真实 do 接口——至少两个
   do 值各被实际执行 min_per_value 次，且干预后实测值与 do 值
   一致的比例（compliance）达到 min_compliance。没有 do 接口的
   变量（如只能观测、不能设定的属性）在此结构性失败，不是
   「证据不足」。
2. invariance（映射不变性）：同一 do 值下，结果分布在不同
   context（回合/环境抽样/时段）间总变差距离不超过
   max_tv_invariance。映射随 context 漂移说明潜变量划分或
   测量通道不稳定。
3. modularity（模块性）：对每个声明的非后代变量，其分布在
   不同 do 值下总变差不超过 max_tv_modularity。干预目标却
   系统性改变非后代，说明 do 操作是「胖手」干预（fat-hand），
   效应不可归因于该变量本身。

判定纪律：任一子测试 fail -> 总判定 fail；无 fail 但有
insufficient_evidence -> 总判定 insufficient_evidence（证据
不足永不通过）；三项全 pass 才 pass。不合成总分，逐项报告
计数、实测值与阈值。

依据（取舍见 docs/o3-intervention-consistency.md）：Pearl 的
模块性/自治性（干预只替换目标变量的结构方程）、Peters 等的
不变性原则、因果表征学习中干预一致性的可辨识性讨论。本模块
只做审计判定，不改变现有预测路径：SCM 条件变量中
color/shape/hidden 后验分格经 audit_current_scm_variables
核查无 do 接口、结构性不通过——现有「干预预测」实为
条件预测 P(y|属性, 动作)，不是 P(y|do(属性))。门控已接
留档（增量 39–40），held/position 已真实送测并通过三子
测试（增量 42，runner 工件链记录）；mass 于增量 43 获得
真 do 接口（adjust_mass 加减负重只改质量档），其 do 声称
仍须送测报告三子测试全 pass 才放行，普通留档不冒充通过。
O3 未关闭。
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Hashable, Optional

PASS = "pass"
FAIL = "fail"
INSUFFICIENT = "insufficient_evidence"


@dataclass(frozen=True)
class Thresholds:
    """事前写死的判定阈值（代码层约定，未经数据拟合）。"""

    min_per_value: int = 8          # 每个 do 值最少实际干预次数
    min_compliance: float = 0.95    # 实测值 == do 值的最低比例
    min_per_context: int = 4        # 不变性：每 (do 值, context) 最少样本
    max_tv_invariance: float = 0.20
    max_tv_modularity: float = 0.20


THRESHOLDS = Thresholds()


@dataclass
class InterventionRecord:
    """一次实际执行的干预及其可观测结果（智能体可见量）。"""

    target: str
    do_value: Hashable
    observed_value: Optional[Hashable]  # 干预后实测目标值；None=未测
    context: str                        # 回合/环境抽样/时段标识
    outcome: Optional[Hashable] = None  # 结果变量取值；None=未观测
    non_descendants: dict = field(default_factory=dict)  # 声明的非后代实测值


# --- 增量 40：报告绑定来源记录，门控重算不采信自报 verdict ---
# Mlin 增量 39 审核点名假绿面：extra_reports 只带 verdict 即可
# 进 do_claims_allowed（伪造 {"variable":"color","verdict":"pass"}
# 曾实测放行）。修复：evaluate 报告携带序列化来源记录与其
# SHA-256 摘要；gate_archive 逐份校验摘要并从记录重算 verdict，
# 自报 verdict 与重算不一致、缺记录或摘要不符者进
# rejected_reports 具名拒绝，永不放行。边界：摘要只绑「报告与
# 所附记录一致」，不证明记录来自真实环境运行——记录来源真实性
# 仍靠运行工件链（runner 留档）与 held/position 真实送测增量。

def _encode_value(v: Any) -> list:
    """可哈希值的确定性编码（类型名 + 原值），防 1 与 "1" 撞摘要。"""
    if isinstance(v, bool) or v is None or isinstance(v, (str, int, float)):
        return [type(v).__name__, v]
    if isinstance(v, tuple):
        return ["tuple", [_encode_value(x) for x in v]]
    return [type(v).__name__, repr(v)]


def serialize_record(r: InterventionRecord) -> dict:
    return {
        "target": r.target,
        "do_value": _encode_value(r.do_value),
        "observed_value": (None if r.observed_value is None
                           else _encode_value(r.observed_value)),
        "context": r.context,
        "outcome": (None if r.outcome is None
                    else _encode_value(r.outcome)),
        "non_descendants": {k: _encode_value(v) for k, v in
                            sorted(r.non_descendants.items())},
    }


def records_digest(serialized: list[dict]) -> str:
    payload = json.dumps(serialized, sort_keys=True,
                         ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _decode_value(enc: Any) -> Hashable:
    type_name, value = enc
    if type_name == "tuple":
        return tuple(_decode_value(x) for x in value)
    if type_name in ("str", "int", "float", "bool", "NoneType"):
        return value
    return value  # 未知类型按编码原样（repr 字符串）参与判定


def deserialize_record(d: dict) -> InterventionRecord:
    return InterventionRecord(
        target=d["target"],
        do_value=_decode_value(d["do_value"]),
        observed_value=(None if d["observed_value"] is None
                        else _decode_value(d["observed_value"])),
        context=d["context"],
        outcome=(None if d["outcome"] is None
                 else _decode_value(d["outcome"])),
        non_descendants={k: _decode_value(v) for k, v in
                         d["non_descendants"].items()})


def _tv_distance(a: Counter, b: Counter) -> float:
    """两经验分布的总变差距离。"""
    na, nb = sum(a.values()), sum(b.values())
    if na == 0 or nb == 0:
        return 1.0
    keys = set(a) | set(b)
    return 0.5 * sum(abs(a[k] / na - b[k] / nb) for k in keys)


def _subtest(status: str, metrics: dict) -> dict:
    return {"status": status, "metrics": metrics}


def evaluate(variable: str, records: list[InterventionRecord],
             thresholds: Thresholds = THRESHOLDS) -> dict:
    """对候选因果变量跑三子测试，返回逐项报告（无合并总分）。"""
    recs = [r for r in records if r.target == variable]
    by_value: dict[Hashable, list[InterventionRecord]] = defaultdict(list)
    for r in recs:
        by_value[r.do_value].append(r)

    # 1. 可操纵性
    counts = {str(v): len(rs) for v, rs in by_value.items()}
    measured = [r for r in recs if r.observed_value is not None]
    compliance = (sum(1 for r in measured
                      if r.observed_value == r.do_value) / len(measured)
                  if measured else None)
    if len(by_value) < 2 or any(len(rs) < thresholds.min_per_value
                                for rs in by_value.values()):
        manip = _subtest(INSUFFICIENT, {
            "counts_per_do_value": counts,
            "min_per_value": thresholds.min_per_value,
            "reason": "do 值不足两个或某 do 值实际干预次数不足"})
    elif compliance is None or len(measured) < len(recs):
        manip = _subtest(INSUFFICIENT, {
            "counts_per_do_value": counts,
            "measured": len(measured), "total": len(recs),
            "reason": "干预后目标值未全测，compliance 不可核"})
    elif compliance < thresholds.min_compliance:
        manip = _subtest(FAIL, {
            "counts_per_do_value": counts, "compliance": compliance,
            "min_compliance": thresholds.min_compliance,
            "reason": "do 操作不能可靠设定该变量"})
    else:
        manip = _subtest(PASS, {
            "counts_per_do_value": counts, "compliance": compliance,
            "min_compliance": thresholds.min_compliance})

    # 2. 映射不变性：同 do 值、跨 context 的结果分布
    worst_tv, inv_detail, inv_insufficient = 0.0, {}, False
    for value, rs in by_value.items():
        by_ctx: dict[str, Counter] = defaultdict(Counter)
        for r in rs:
            if r.outcome is not None:
                by_ctx[r.context][r.outcome] += 1
        usable = {c: dist for c, dist in by_ctx.items()
                  if sum(dist.values()) >= thresholds.min_per_context}
        if len(usable) < 2:
            inv_insufficient = True
            inv_detail[str(value)] = {
                "usable_contexts": sorted(usable),
                "reason": "可用 context 不足两个"}
            continue
        ctxs = sorted(usable)
        pair_tv = max(_tv_distance(usable[a], usable[b])
                      for i, a in enumerate(ctxs) for b in ctxs[i + 1:])
        worst_tv = max(worst_tv, pair_tv)
        inv_detail[str(value)] = {"usable_contexts": ctxs,
                                  "max_pairwise_tv": pair_tv}
    if not by_value or inv_insufficient:
        invariance = _subtest(INSUFFICIENT, {
            "per_do_value": inv_detail,
            "min_per_context": thresholds.min_per_context,
            "reason": "某 do 值下可用 context 不足，不变性不可核"})
    elif worst_tv > thresholds.max_tv_invariance:
        invariance = _subtest(FAIL, {
            "per_do_value": inv_detail, "worst_tv": worst_tv,
            "max_tv_invariance": thresholds.max_tv_invariance,
            "reason": "同 do 值的结果分布随 context 漂移"})
    else:
        invariance = _subtest(PASS, {
            "per_do_value": inv_detail, "worst_tv": worst_tv,
            "max_tv_invariance": thresholds.max_tv_invariance})

    # 3. 模块性：声明的非后代分布跨 do 值不变
    nd_names = sorted({name for r in recs for name in r.non_descendants})
    mod_detail, mod_insufficient, mod_worst = {}, False, 0.0
    if not nd_names:
        modularity = _subtest(INSUFFICIENT, {
            "declared_non_descendants": [],
            "reason": "未声明/未测非后代，胖手干预不可排除"})
    else:
        for name in nd_names:
            dists = {}
            for value, rs in by_value.items():
                dist = Counter(r.non_descendants[name] for r in rs
                               if name in r.non_descendants)
                if sum(dist.values()) >= thresholds.min_per_value:
                    dists[str(value)] = dist
            if len(dists) < 2:
                mod_insufficient = True
                mod_detail[name] = {"reason": "某 do 值下非后代样本不足"}
                continue
            vals = sorted(dists)
            pair_tv = max(_tv_distance(dists[a], dists[b])
                          for i, a in enumerate(vals) for b in vals[i + 1:])
            mod_worst = max(mod_worst, pair_tv)
            mod_detail[name] = {"max_pairwise_tv": pair_tv}
        if mod_insufficient:
            modularity = _subtest(INSUFFICIENT, {
                "per_non_descendant": mod_detail,
                "reason": "非后代样本不足，模块性不可核"})
        elif mod_worst > thresholds.max_tv_modularity:
            modularity = _subtest(FAIL, {
                "per_non_descendant": mod_detail, "worst_tv": mod_worst,
                "max_tv_modularity": thresholds.max_tv_modularity,
                "reason": "干预目标系统性改变非后代（胖手干预）"})
        else:
            modularity = _subtest(PASS, {
                "per_non_descendant": mod_detail, "worst_tv": mod_worst,
                "max_tv_modularity": thresholds.max_tv_modularity})

    subtests = {"manipulability": manip, "invariance": invariance,
                "modularity": modularity}
    statuses = [s["status"] for s in subtests.values()]
    verdict = (FAIL if FAIL in statuses
               else INSUFFICIENT if INSUFFICIENT in statuses else PASS)
    return {
        "variable": variable,
        "verdict": verdict,
        "subtests": subtests,
        "thresholds": {
            "min_per_value": thresholds.min_per_value,
            "min_compliance": thresholds.min_compliance,
            "min_per_context": thresholds.min_per_context,
            "max_tv_invariance": thresholds.max_tv_invariance,
            "max_tv_modularity": thresholds.max_tv_modularity,
        },
        "n_records": len(recs),
        # 增量 40：来源记录与摘要随报告走，门控据此重算，
        # 自报 verdict 本身不构成放行依据。
        "records": [serialize_record(r) for r in recs],
        "records_digest": records_digest(
            [serialize_record(r) for r in recs]),
        "note": "逐项判定，不合成总分；证据不足永不通过",
    }


def audit_current_scm_variables() -> list[dict]:
    """核查当前 SCM 条件变量的 do 接口（对照 env 动作集）。

    env 动作中没有任何动作能设定 color/shape，hidden 后验分格
    是推断量更无 do 接口；故三者结构性不通过可操纵性。mass
    于增量 43 获得 adjust_mass 真 do 接口（加减负重只改质量
    档 1–3，规则引擎按新质量结算），held/位置可由
    lift/drop/push 部分设定；三者均须送测报告三子测试全 pass
    才进 do_claims_allowed，无报告时判定 insufficient_evidence，
    不冒充通过。
    """
    rows = [
        ("color", "SCM 条件变量", None),
        ("shape", "SCM 条件变量", None),
        ("mass", "SCM 条件变量（条件节点）",
         "adjust_mass（加减负重，只改质量档 1–3）"),
        ("hidden_posterior_bin", "SCM 条件变量（增量 24 候选）", None),
        ("held", "未进 SCM 条件集", "lift/drop"),
        ("position", "未进 SCM 条件集", "push/drop（受阻挡/占用约束）"),
    ]
    out = []
    for name, role, do_interface in rows:
        if do_interface is None:
            verdict, reason = FAIL, "无 do 接口：只能观测/推断，不能设定"
        else:
            verdict, reason = INSUFFICIENT, "有 do 接口但尚无送测记录"
        out.append({"variable": name, "role": role,
                    "do_interface": do_interface,
                    "verdict": verdict, "reason": reason})
    return out


# --- 增量 39：门控接留档 + do 声称机检 ---
# Mlin 增量 38 审核两点采纳：阈值标注先验线非校准线；分格粒度
# 预写死防变相调参（改粒度 = 改定义，须留痕并计调参账）。

GRANULARITY = {
    "context": "episode_id（回合标识；不得事后合并/拆分 context）",
    "outcome": "离散结果类别原值（不合并类别）",
    "non_descendant": "声明变量离散原值（不分箱）",
    "do_value": "do 接口实际设定值原值",
}


def gate_archive(extra_reports: Optional[list[dict]] = None) -> dict:
    """每次运行工件携带的 O3 门控留档（增量 39）。

    只留档与机检，不改变预测路径：当前 SCM 预测在留档中明示为
    条件预测而非 do 预测；do_claims_allowed 只含三子测试全 pass
    的变量（当前为空）。extra_reports 为 evaluate() 报告，可把
    未来 held/position 送测结果并入同一留档格式。

    增量 40（Mlin 增量 39 审核假绿面）：不采信报告自报 verdict。
    每份 extra_report 必须携带来源 records 与 records_digest；
    摘要不符、缺记录、记录 target 与 variable 不符、或自报
    verdict 与从记录重算不一致者，进 rejected_reports 具名
    拒绝。submitted_reports 存重算报告而非自报原件。同一变量
    多份被接受报告须全部 pass 才放行（一份 fail 即不放行，
    防挑一份 pass 送审）。摘要只绑报告与所附记录一致，不证明
    记录来自真实环境运行。
    """
    rows = audit_current_scm_variables()
    reports, rejected = [], []
    for rep in extra_reports or []:
        var = rep.get("variable") if isinstance(rep, dict) else None
        serialized = rep.get("records") if isinstance(rep, dict) else None
        if not var or not isinstance(serialized, list) or not serialized:
            rejected.append({"variable": var,
                             "reason": "missing_source_records：报告未携带"
                                       "来源记录，自报 verdict 不采信"})
            continue
        if rep.get("records_digest") != records_digest(serialized):
            rejected.append({"variable": var,
                             "reason": "records_digest_mismatch：摘要与"
                                       "所附记录不一致"})
            continue
        try:
            recs = [deserialize_record(d) for d in serialized]
        except (KeyError, TypeError, ValueError) as exc:
            rejected.append({"variable": var,
                             "reason": f"records_unreadable：{exc!r}"})
            continue
        if any(r.target != var for r in recs):
            rejected.append({"variable": var,
                             "reason": "record_target_mismatch：记录 "
                                       "target 与报告 variable 不符"})
            continue
        recomputed = evaluate(var, recs)
        if rep.get("verdict") != recomputed["verdict"]:
            rejected.append({
                "variable": var,
                "claimed_verdict": rep.get("verdict"),
                "recomputed_verdict": recomputed["verdict"],
                "reason": "verdict_mismatch：自报 verdict 与从来源"
                          "记录重算不一致"})
            continue
        reports.append(recomputed)
    by_var: dict[str, list[str]] = defaultdict(list)
    for r in reports:
        by_var[r["variable"]].append(r["verdict"])
    allowed = sorted(v for v, vs in by_var.items()
                     if all(x == PASS for x in vs))
    # 增量 42：有被接受送测报告的变量，审计行 verdict 以重算
    # 报告为准（无报告时维持 insufficient，不冒充通过）。
    for row in rows:
        verdicts = by_var.get(row["variable"])
        if verdicts:
            row["verdict"] = (PASS if all(v == PASS for v in verdicts)
                              else FAIL if FAIL in verdicts
                              else INSUFFICIENT)
            row["reason"] = "送测报告已重算，见 submitted_reports"
    return {
        "gate": "o3_intervention_consistency",
        "thresholds": {
            "min_per_value": THRESHOLDS.min_per_value,
            "min_compliance": THRESHOLDS.min_compliance,
            "min_per_context": THRESHOLDS.min_per_context,
            "max_tv_invariance": THRESHOLDS.max_tv_invariance,
            "max_tv_modularity": THRESHOLDS.max_tv_modularity,
            "threshold_kind": "prior_not_calibrated",
            "threshold_note": ("先验线：事前约定，未用试点/正式数据"
                               "校准；改阈值须留痕并计调参账"),
        },
        "granularity": dict(GRANULARITY),
        "variable_audit": rows,
        "submitted_reports": reports,
        "rejected_reports": rejected,
        "do_claims_allowed": allowed,
        "prediction_claim": (
            "conditional_not_do：当前 SCM 预测为 P(y|属性,动作)，"
            "不得表述为 P(y|do(属性))；仅 do_claims_allowed 内"
            "变量可作 do 声称"),
        "note": "逐项判定，不合成总分；证据不足永不通过；O3 未关闭",
    }


def check_do_claim(archive: dict, variable: str) -> dict:
    """机检一条 do 声称：变量不在 do_claims_allowed 即拒绝并点名。"""
    allowed = archive.get("do_claims_allowed", [])
    if variable in allowed:
        return {"variable": variable, "allowed": True,
                "reason": "三子测试全 pass，已在留档 do_claims_allowed"}
    audit = {r["variable"]: r for r in archive.get("variable_audit", [])}
    row = audit.get(variable)
    rejected = [r for r in archive.get("rejected_reports", [])
                if r.get("variable") == variable]
    if rejected:
        reason = f"送审报告被拒（{rejected[0]['reason']}）"
    else:
        reason = (row["reason"] if row else
                  "未送测/未通过三子测试，证据不足永不通过")
    return {"variable": variable, "allowed": False,
            "verdict": row["verdict"] if row else INSUFFICIENT,
            "reason": f"do 声称被拒：{reason}"}
