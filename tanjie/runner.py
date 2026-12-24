"""实验运行器（协议第 5、8 节）：四关流程、状态携带/重置对照臂、留档工件。

留档工件输出 JSON：审计记录、预测登记表、调参日志格式、失败案例（最差 10%）。
正式规模四关各 30 回合、5 个主种子；冒烟通过参数缩小。
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Optional

from . import costs, metrics
from .agent import TanjieAgent
from .env import MAX_STEPS, GridWorldEnv, make_agent_interface
from .rules import rule_type_diversity
from .types import canonical_hash
from .systems import build_agent

STAGES = ("observe", "intervene", "transfer", "shift")
DIFFICULTIES = ("simple", "medium", "hard")


def _median_or_nan(values: list[float]) -> float:
    vals = sorted(v for v in values if v == v)
    if not vals:
        return float("nan")
    mid = len(vals) // 2
    return vals[mid] if len(vals) % 2 else (vals[mid - 1] + vals[mid]) / 2


def _diversity_aggregate(episodes: list[dict]) -> dict:
    """多样性协变量聚合（协议 2.3）：按回合初始构成求均值与类型总计数。"""
    if not episodes:
        return {"episodes": 0, "distinct_type_count_mean": None,
                "shannon_entropy_bits_mean": None,
                "effective_type_count_mean": None,
                "diversity_index_mean": None, "type_counts_total": {}}
    divs = [e["rule_type_diversity"] for e in episodes]
    type_totals: dict[str, int] = {}
    for d in divs:
        for t, c in d["type_counts"].items():
            type_totals[t] = type_totals.get(t, 0) + c
    n = len(divs)
    return {
        "episodes": n,
        "distinct_type_count_mean":
            sum(d["distinct_type_count"] for d in divs) / n,
        "shannon_entropy_bits_mean":
            sum(d["shannon_entropy_bits"] for d in divs) / n,
        "effective_type_count_mean":
            sum(d["effective_type_count"] for d in divs) / n,
        "diversity_index_mean":
            sum(d["diversity_index"] for d in divs) / n,
        "type_counts_total": dict(sorted(type_totals.items())),
    }


def _diversity_by_difficulty(episodes: list[dict]) -> dict:
    return {diff: _diversity_aggregate(
                [e for e in episodes if e.get("difficulty") == diff])
            for diff in DIFFICULTIES}


def derive_seed(master_seed: int, *parts) -> int:
    """种子派生：主种子 + 路径哈希（协议第 5、8 节种子清单）。"""
    text = ":".join([str(master_seed)] + [str(p) for p in parts])
    return int(hashlib.sha256(text.encode()).hexdigest()[:12], 16)


def tuning_log_entry(config: dict, seed: int, metric_values: dict) -> dict:
    """调参日志格式（协议第 4 节）：{config_hash, config, seed, metrics, timestamp}。"""
    import time
    return {"config_hash": hashlib.sha256(
                json.dumps(config, sort_keys=True).encode()).hexdigest(),
            "config": config, "seed": seed, "metrics": metric_values,
            "timestamp": time.time()}


def _permutation(rng: random.Random) -> dict:
    """迁移关颜色/形状映射置换（协议第 5 节）。"""
    colors = list(range(4)); rng.shuffle(colors)
    shapes = list(range(3)); rng.shuffle(shapes)
    return {"color": dict(enumerate(colors)), "shape": dict(enumerate(shapes))}


def run_episode(agent: TanjieAgent, stage: str, seed: int,
                max_steps: int = MAX_STEPS,
                permutation: Optional[dict] = None) -> dict:
    env = GridWorldEnv(stage=stage, permutation=permutation,
                       shift=(stage == "shift"))
    obs = env.reset(seed=seed, rule_set_id=f"{stage}-{seed}")
    interface = make_agent_interface(env)  # 智能体只拿窄接口（审查修复 A）
    agent.begin_episode(stage, max_steps)
    # 评估方配对证据：规则集+初始布局（含隐藏类别）指纹，八系统同题应一致
    initial_state_hash = canonical_hash({
        "rules": [(r.rule_id, r.type, r.predicate, r.params) for r in env.rules],
        "objects": [(o.id, o.x, o.y, o.color, o.shape, o.mass, o.hidden)
                    for o in env.objects],
        "permutation": permutation,
    })
    # 评估方协变量（协议 2.3）：回合初始规则类型多样性，智能体不可见
    initial_diversity = rule_type_diversity(env.rules)
    episode_difficulty = env.episode_difficulty
    records = []
    predictions, outcomes, confidences, correct_flags = [], [], [], []
    calibrated_confidences = []
    probe_predictions, probe_outcomes = [], []
    abstained_confidences, acted_confidences = [], []
    losses: list[float] = []
    for _ in range(max_steps):
        if env.done:
            break
        obs, record = agent.act(interface, obs, stage)
        records.append(record)
        if record.get("abstained"):
            abstained_confidences.append(record["abstain_confidence"])
        outcome = record.get("outcome")
        if outcome:
            predictions.append(outcome["predicted_dist"])
            outcomes.append(outcome["displacement_category"])
            confidences.append(outcome["confidence"])
            # 校准置信度为预测时点样本外量（增量 11）；旧记录
            # 无此字段时退化为原始置信度，不静默缺列。
            calibrated_confidences.append(
                outcome.get("calibrated_confidence", outcome["confidence"]))
            correct_flags.append(outcome["correct"])
            acted_confidences.append(outcome["confidence"])
            ll, _ = metrics.log_loss([outcome["predicted_dist"]],
                                     [outcome["displacement_category"]])
            losses.append(ll)
        probe = record.get("observe_probe")
        if probe:
            # 评估方侧反事实评分（审查修复第 6 条）：真值位移由匹配的
            # R1 规则 k 决定（无匹配为默认 1），智能体不可见真值。
            target = next((o for o in env.objects if o.id == probe["obj_id"]), None)
            true_k = 1
            if target is not None:
                for r in env.rules:
                    if r.type == "R1" and r.matches(target):
                        true_k = r.params["k"]
                        break
            probe_predictions.append(probe["predicted_dist"])
            probe_outcomes.append(str(max(-2, min(2, true_k))))
    probe_brier = metrics.brier_score(probe_predictions, probe_outcomes) \
        if probe_predictions else float("nan")
    if stage == "observe":
        # 观察关主分数为探针反事实 Brier（审查修复第 6 条），口径标注
        predictions, outcomes = probe_predictions, probe_outcomes
    brier = metrics.brier_score(predictions, outcomes) if predictions else float("nan")
    ll, truncations = metrics.log_loss(predictions, outcomes) if predictions else (float("nan"), 0)
    ece = metrics.expected_calibration_error(confidences, correct_flags) \
        if confidences else float("nan")
    ece_calibrated = metrics.expected_calibration_error(
        calibrated_confidences, correct_flags) \
        if calibrated_confidences else float("nan")
    abstentions = sum(1 for r in records if r.get("abstained"))
    result = {
        "stage": stage, "seed": seed,
        "steps": env.step_count, "interventions": env.interventions_used,
        # 总账 = 动作 + 计算 + 回滚 + 巩固，全部回合内强制（审查修复第 4 条）
        "energy_used": env.energy_used,
        "energy_ledger": dict(env.energy_ledger),
        "action_energy": env.energy_ledger["action"],
        "compute_energy": env.energy_ledger["compute"],
        "rollback_energy": env.energy_ledger["rollback"],
        "consolidation_energy": env.energy_ledger["consolidation"],
        "brier": brier, "log_loss": ll, "log_loss_truncations": truncations,
        # ECE 双列（增量 11）：ece 为原始置信度（旧口径不变），
        # ece_calibrated 为预测时点校准置信度的样本外 ECE。
        "ece": ece, "ece_calibrated": ece_calibrated,
        "calibration": agent.uncertainty.calibration_summary(),
        "abstention_rate": abstentions / max(1, len(records)),
        "abstention_selectivity": metrics.abstention_selectivity(
            abstained_confidences, acted_confidences),
        "probe_brier": probe_brier,
        "probe_count": len(probe_predictions),
        "brier_scope_episode": ("observe_counterfactual_probe"
                                if stage == "observe" else "intervention_outcome"),
        "prediction_missing_count": sum(
            1 for a in env.audit_log if a.prediction_missing),
        "budget_violations": [a.budget_violation for a in env.audit_log
                              if a.budget_violation],
        "initial_state_hash": initial_state_hash,
        # 规则类型多样性协变量（协议 v1.1 2.3，评估方字段）：
        # difficulty 为回合实际难度；initial 为抽题时构成（协变量本体），
        # final 为回合结束构成（变天增删规则后可能不同）。
        "difficulty": episode_difficulty,
        "rule_type_diversity": initial_diversity,
        "rule_type_diversity_final": rule_type_diversity(env.rules),
        "shift_record": env.shift_record,
        "shift_scheduled_step": env.shift_scheduled_step,
        "shift_exposed": env.shift_record is not None,
        "terminated_early": bool(env.done and env.step_count < max_steps),
        "termination_reason": (
            next((a.budget_violation for a in reversed(env.audit_log)
                  if a.budget_violation), None)
            or ("energy_budget" if env.done and env.step_count < max_steps
                else None)),
        "rule_statement": agent.rule_statement() if stage == "observe" else None,
        "rule_statement_score": (
            metrics.rule_statement_f1(agent.rule_statement(),
                                      [r.type for r in env.rules])
            if stage == "observe" else None),
        "audit_log": [a.to_dict() for a in env.audit_log],
        "prediction_registry": {
            pid: {"hash": rec["hash"],
                  "verified": env.verify_prediction(pid)}
            for pid, rec in env.predictions.items()},
        "loss_series": losses,
        # 隐藏后验剖面回合末摘要（增量 9，智能体内部状态留档，
        # 非判定依据；消融系统 enabled=False、边际恒均匀）
        "hidden_posterior": agent.scm.hidden_posterior_summary(),
    }
    if stage == "shift" and env.shift_record:
        latency, censored = metrics.detection_latency(
            losses, min(env.shift_record["step"], max(0, len(losses) - 1)))
        result["detection_latency"] = latency
        result["detection_censored"] = censored
    return result


def run_experiment(system: str, master_seed: int = 0,
                   episodes_per_stage: int = 30, max_steps: int = MAX_STEPS,
                   carry_state: bool = True,
                   pretrain_samples: Optional[int] = None) -> dict:
    """四关全流程。carry_state=True 为状态携带臂，False 为关间重置对照臂（协议 10.5）。"""
    agent = build_agent(system, seed=derive_seed(master_seed, system, "agent"))
    pretrain_report = None
    if agent.config.pretrain_samples > 0:
        pretrain_report = agent.pretrain(
            env_factory=lambda: GridWorldEnv(stage="intervene"),
            samples=pretrain_samples)
    # 迁移置换与环境种子均与系统无关（审查修复 1：八系统同题配对）
    rng = random.Random(derive_seed(master_seed, "env", "permutation"))
    permutation = _permutation(rng)
    stage_results: dict[str, list[dict]] = {}
    seed_manifest = []
    for stage in STAGES:
        if not carry_state:
            agent = build_agent(system, seed=derive_seed(master_seed, system, stage))
            if agent.config.pretrain_samples > 0:
                agent.pretrain(env_factory=lambda: GridWorldEnv(stage="intervene"),
                               samples=pretrain_samples)
        episodes = []
        for ep in range(episodes_per_stage):
            seed = derive_seed(master_seed, "env", stage, ep)
            seed_manifest.append({"stage": stage, "episode": ep, "seed": seed})
            episodes.append(run_episode(
                agent, stage, seed, max_steps=max_steps,
                permutation=permutation if stage in ("transfer", "shift") else None))
        stage_results[stage] = episodes
    summary = {}
    for stage, episodes in stage_results.items():
        # 变天关指标只算实际暴露回合（审查修复 2）；其余关算全部回合
        metric_eps = [e for e in episodes if e["shift_exposed"]] \
            if stage == "shift" else episodes
        briers = [e["brier"] for e in metric_eps if e["brier"] == e["brier"]]
        med, lo, hi = metrics.median_bootstrap_ci(briers, seed=master_seed,
                                                  resamples=2000)
        probe_briers = [e["probe_brier"] for e in episodes
                        if e["probe_brier"] == e["probe_brier"]]
        probe_med, _, _ = metrics.median_bootstrap_ci(
            probe_briers, seed=master_seed, resamples=2000)
        entry = {
            "episodes": len(episodes),
            "brier_median": med, "brier_ci95": [lo, hi],
            "brier_scope": ("shift_exposed_only" if stage == "shift"
                            else "observe_counterfactual_probe"
                            if stage == "observe" else "all"),
            "probe_brier_median": probe_med,
            # ECE 双列中位数（增量 11，原始/校准样本外）
            "ece_median": _median_or_nan(
                [e["ece"] for e in metric_eps]),
            "ece_calibrated_median": _median_or_nan(
                [e.get("ece_calibrated", float("nan")) for e in metric_eps]),
            "abstention_rate_mean": (
                sum(e["abstention_rate"] for e in episodes) / len(episodes)
                if episodes else 0.0),
            "energy_total": sum(e["energy_used"] for e in episodes),
            "energy_ledger_total": {
                cat: sum(e["energy_ledger"][cat] for e in episodes)
                for cat in ("action", "compute", "rollback", "consolidation")},
            "interventions_total": sum(e["interventions"] for e in episodes),
            "early_terminated_episodes": sum(
                1 for e in episodes if e["terminated_early"]),
            # 多样性协变量：本关整体 + 按难度分层（协议 2.3）
            "rule_type_diversity": _diversity_aggregate(episodes),
            "rule_type_diversity_by_difficulty":
                _diversity_by_difficulty(episodes),
        }
        if stage == "observe":
            f1s = [e["rule_statement_score"]["f1"] for e in episodes
                   if e.get("rule_statement_score")]
            entry["rule_statement_f1_median"] = (
                sorted(f1s)[len(f1s) // 2] if f1s else None)
        if stage == "shift":
            exposed = [e for e in episodes if e["shift_exposed"]]
            latencies = [e["detection_latency"] for e in exposed
                         if e.get("detection_latency") is not None]
            entry.update({
                "shift_exposed_episodes": len(exposed),
                "shift_unexposed_episodes": len(episodes) - len(exposed),
                "shift_exposure_rate": (len(exposed) / len(episodes)
                                        if episodes else float("nan")),
                "shift_unexposed_due_step_cap": sum(
                    1 for e in episodes if not e["shift_exposed"]
                    and e["shift_scheduled_step"] is not None
                    and e["steps"] < e["shift_scheduled_step"]),
                "detection_latency_median_exposed": (
                    sorted(latencies)[len(latencies) // 2]
                    if latencies else None),
                "detection_censored_exposed": sum(
                    1 for e in exposed if e.get("detection_censored")),
            })
        summary[stage] = entry
    # 失败案例：指标最差 10% 回合全记录（协议第 8 节）
    all_episodes = [e for eps in stage_results.values() for e in eps
                    if e["brier"] == e["brier"]]
    all_episodes.sort(key=lambda e: -e["brier"])
    worst = all_episodes[:max(1, len(all_episodes) // 10)] if all_episodes else []
    return {
        "system": system, "master_seed": master_seed,
        "carry_state": carry_state,
        "pretrain_report": pretrain_report,
        "seed_manifest": seed_manifest,
        "summary": summary,
        # 多样性协变量总表（协议 2.3）：跨关按难度 + 阶段×难度矩阵，
        # 跨难度效应解释时作协变量/分层依据，评估方字段。
        "rule_type_diversity_covariate": {
            "definition": ("distinct_type_count=回合初始规则类型集合大小；"
                           "shannon_entropy_bits=类型比例 Shannon 熵；"
                           "effective_type_count=2^H；"
                           "diversity_index=distinct/rule_count"),
            "by_difficulty": _diversity_by_difficulty(
                [e for eps in stage_results.values() for e in eps]),
            "by_stage_and_difficulty": {
                stage: _diversity_by_difficulty(eps)
                for stage, eps in stage_results.items()},
        },
        "stage_results": stage_results,
        "failure_cases_worst10pct": [
            {"stage": e["stage"], "seed": e["seed"], "brier": e["brier"]}
            for e in worst],
        "tuning_log": [],
        "compute_cost_config_version": costs.COMPUTE_COST_CONFIG_VERSION,
        "compute_cost_config_hash": costs.compute_cost_config_hash(),
        "protocol_version": "tanjie-minimal-experiment-protocol-v1.1-2026-12-23",
    }


def write_artifacts(result: dict, out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"run-{result['system']}-seed{result['master_seed']}.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str),
                    encoding="utf-8")
    return path
