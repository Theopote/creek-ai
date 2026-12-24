"""Pareto 仲裁 vs 标量消融轨迹分叉诊断（增量 19）。

背景：增量 18 复试点（docs/pilot-2026-12-24c.md）标量消融三关
均优于 Pareto，止损纪律要求下一增量不往覆盖/偏好系数加
复杂度，先诊断两条轨迹在哪里、因为什么分叉。本模块只做
诊断，不改任何选择口径、不构成调参：

1. 反事实复算：步记录账本（agent 步记录 arbitration.ledger）
   只记本模式分数（pareto 记 front_preference、scalar 记
   scalar_score），但四维目标、余量、探索幅度与权重记账齐全，
   故另一模式的胜者在同一步、同候选集上可精确复算。复算
   胜者与账本 selected_index 不一致时明示 mismatch，不静默
   采信（账本口径漂移的哨兵）。
2. 分叉归因分类（同一步反事实）：
   - agree：两模式选同一候选；
   - scalar_winner_dominated：标量胜者被支配，Pareto 前沿
     结构性排除它（前沿限制本身在起作用）；
   - front_preference_override：标量胜者在前沿上，但前沿内
     状态依赖偏好选了别人（偏好形态在起作用）。
   两类分开计数，才能回答「是前沿限制贵，还是偏好形态贵」。
3. 配对轨迹比较：同种子两臂步记录逐歩对齐，报首个动作
   分叉步、分叉前一致步数、两臂动作构成与结构提交步号。
   分叉之后两臂历史不同，逐歩反事实只在分叉前（同历史）
   有因果含义；分叉后只报构成差异，不冒充归因。

已知结构事实（复算时如实呈现，不修）：标量分的稳态项
w_homeostasis*margin 对同一步全部候选为常数，不影响排序，
标量排序实际由信息增益+覆盖-代价决定；稳态收益维由信息
增益与代价折算（modules.homeostatic_benefit），与另两维
相关，支配判定中不构成独立证据。诊断数值均为试点冒烟，
不构成框架结论。
"""
from __future__ import annotations

import statistics
from collections import Counter
from typing import Optional

_OBJECTIVES = ("information_gain", "coverage_novelty",
               "homeostatic_benefit", "cost")


def _maximization(objectives: dict) -> tuple:
    return (objectives["information_gain"],
            objectives["coverage_novelty"],
            objectives["homeostatic_benefit"],
            -objectives["cost"])


def _dominates(a: dict, b: dict) -> bool:
    av, bv = _maximization(a), _maximization(b)
    return all(x >= y for x, y in zip(av, bv)) and \
        any(x > y for x, y in zip(av, bv))


def scalar_score(objectives: dict, margin: float, weights: dict) -> float:
    """标量消融分复算（与 IntrinsicMotivation.select 内联口径一致）。"""
    return (weights["w_info"] * objectives["information_gain"]
            + weights["w_coverage"] * objectives["coverage_novelty"]
            + weights["w_homeostasis"] * margin
            - weights["w_cost"] * objectives["cost"])


def front_preference(objectives: dict, amplitude: float,
                     weights: dict) -> float:
    """前沿内偏好复算（增量 18 绝对尺度口径）。"""
    explore = (weights["w_info"] * objectives["information_gain"]
               + weights["w_coverage"] * objectives["coverage_novelty"])
    conserve = (objectives["homeostatic_benefit"]
                - weights["w_cost"] * objectives["cost"])
    return amplitude * explore + (1.0 - amplitude) * conserve


def counterfactual(arbitration: dict) -> Optional[dict]:
    """对一步仲裁账本复算两模式胜者并分类分叉原因。

    arbitration 为步记录中 arbitration.to_dict() 的形态。
    无可行候选（selected_index 为 None）时返回 None——两模式
    同样无可选，不构成分叉。复算与账本不一致时在结果中以
    recompute_mismatch 明示（哨兵，不抛错吞掉整批诊断）。
    """
    ledger = arbitration.get("ledger") or []
    feasible = [e for e in ledger if e.get("feasible")]
    if not feasible or arbitration.get("selected_index") is None:
        return None
    weights = arbitration["parameters"]["scalar_weights"]
    margin = arbitration["margin"]
    amplitude = arbitration["exploration_amplitude"]

    # 标量胜者：可行候选中标量分最大，并列取输入序靠前
    # （与 select 的严格大于更新一致）。
    scalar_winner = max(
        feasible,
        key=lambda e: (scalar_score(e["objectives"], margin, weights),
                       -e["index"]))
    # Pareto 前沿与前沿内偏好胜者（决胜序同 select）。
    front = [e for e in feasible
             if not any(_dominates(o["objectives"], e["objectives"])
                        for o in feasible if o is not e)]

    def _pref_key(e):
        o = e["objectives"]
        return (front_preference(o, amplitude, weights),
                o["information_gain"], o["coverage_novelty"],
                o["homeostatic_benefit"], -o["cost"], -e["index"])

    pareto_winner = max(front, key=_pref_key)
    if scalar_winner["index"] == pareto_winner["index"]:
        cause = "agree"
    elif scalar_winner not in front:
        cause = "scalar_winner_dominated"
    else:
        cause = "front_preference_override"
    mode = arbitration.get("mode")
    recomputed_selected = (pareto_winner if mode == "pareto"
                           else scalar_winner)["index"]
    deltas = {k: pareto_winner["objectives"][k]
              - scalar_winner["objectives"][k] for k in _OBJECTIVES}
    return {
        "mode": mode,
        "cause": cause,
        "feasible_count": len(feasible),
        "front_size": len(front),
        "front_share": len(front) / len(feasible),
        "scalar_winner_index": scalar_winner["index"],
        "pareto_winner_index": pareto_winner["index"],
        "scalar_winner_action": scalar_winner["action"].get("type"),
        "pareto_winner_action": pareto_winner["action"].get("type"),
        "objective_deltas_pareto_minus_scalar": deltas,
        "exploration_amplitude": amplitude,
        "recompute_mismatch": recomputed_selected
        != arbitration["selected_index"],
    }


def analyze_records(records: list[dict]) -> dict:
    """聚合一臂步记录的反事实分叉统计（同历史口径见模块注释）。"""
    rows = []
    for record in records:
        arbitration = record.get("arbitration")
        if not arbitration:
            continue
        row = counterfactual(arbitration)
        if row is not None:
            row["step"] = record.get("step")
            rows.append(row)
    causes = Counter(r["cause"] for r in rows)
    disagree = [r for r in rows if r["cause"] != "agree"]

    def _mean(values):
        return statistics.mean(values) if values else None

    return {
        "arbitration_steps": len(rows),
        "cause_counts": dict(sorted(causes.items())),
        "disagreement_rate": (len(disagree) / len(rows)) if rows else None,
        "front_size_mean": _mean([r["front_size"] for r in rows]),
        "front_share_mean": _mean([r["front_share"] for r in rows]),
        "recompute_mismatches": sum(
            1 for r in rows if r["recompute_mismatch"]),
        "disagreement_objective_deltas_mean": {
            k: _mean([r["objective_deltas_pareto_minus_scalar"][k]
                      for r in disagree]) for k in _OBJECTIVES},
        "disagreement_action_pairs": dict(sorted(Counter(
            (r["scalar_winner_action"], r["pareto_winner_action"])
            for r in disagree).items())),
        "amplitude_mean": _mean(
            [r["exploration_amplitude"] for r in rows]),
    }


def _action_key(record: dict):
    action = record.get("action") or {}
    return (action.get("type"), action.get("obj_id"),
            tuple(action["direction"]) if action.get("direction")
            else None)


def _composition(records: list[dict]) -> dict:
    counts = Counter((r.get("action") or {}).get("type", "unknown")
                     for r in records)
    total = sum(counts.values())
    return {k: {"n": v, "share": v / total if total else None}
            for k, v in sorted(counts.items())}


def _structural_commit_steps(records: list[dict]) -> list:
    return [r.get("step") for r in records
            if (r.get("structural_change") or {}).get("committed")]


def _ledger_key(record: dict):
    arbitration = record.get("arbitration")
    if not arbitration:
        return None
    return tuple(
        (e["index"], e["action"].get("type"), e["action"].get("obj_id"),
         tuple(sorted(e["objectives"].items())), e["feasible"])
        for e in arbitration.get("ledger") or [])


def compare_paired(pareto_records: list[dict],
                   scalar_records: list[dict]) -> dict:
    """同种子配对轨迹比较：首分叉步 + 分叉前反事实 + 构成差。

    两臂须同回合、同环境种子（调用方保证，如 run_experiment
    同 master_seed 两臂）。状态携带（carry_state）下前一关的
    分叉会带入本关：动作相同但账本已不同，说明内部状态早已
    分开，此时首个动作分叉不可归因于本步仲裁，明示
    state_already_diverged，不冒充因果。仅当分叉步两臂账本
    逐项相同（同候选集、同目标值）时，分类才是直接原因。
    identical_prefix_steps 计动作与账本双同的前缀长度。
    """
    first_divergence = None
    for i, (p, s) in enumerate(zip(pareto_records, scalar_records)):
        if _action_key(p) != _action_key(s):
            first_divergence = i
            break
    identical_prefix = 0
    for p, s in zip(pareto_records, scalar_records):
        if _action_key(p) != _action_key(s) or \
                _ledger_key(p) != _ledger_key(s):
            break
        identical_prefix += 1
    prefix = pareto_records[:identical_prefix]
    divergence_cause = None
    if first_divergence is not None:
        p = pareto_records[first_divergence]
        s = scalar_records[first_divergence]
        if _ledger_key(p) != _ledger_key(s):
            divergence_cause = "state_already_diverged"
        elif p.get("arbitration"):
            row = counterfactual(p["arbitration"])
            divergence_cause = row["cause"] if row else None
    return {
        "steps_pareto": len(pareto_records),
        "steps_scalar": len(scalar_records),
        "first_divergence_index": first_divergence,
        "first_divergence_step": (
            pareto_records[first_divergence].get("step")
            if first_divergence is not None else None),
        "first_divergence_cause": divergence_cause,
        "identical_prefix_steps": identical_prefix,
        "prefix_counterfactual": analyze_records(prefix),
        "pareto_composition": _composition(pareto_records),
        "scalar_composition": _composition(scalar_records),
        "pareto_structural_commit_steps":
            _structural_commit_steps(pareto_records),
        "scalar_structural_commit_steps":
            _structural_commit_steps(scalar_records),
    }
