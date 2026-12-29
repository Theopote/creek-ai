"""实验运行器（协议第 5、8 节）：四关流程、状态携带/重置对照臂、留档工件。

留档工件输出 JSON：审计记录、预测登记表、调参日志格式、失败案例（最差 10%）。
正式规模四关各 30 回合、5 个主种子；冒烟通过参数缩小。
"""
from __future__ import annotations

import hashlib
import json
import math
import statistics
import random
import uuid
from pathlib import Path
from typing import Optional

from . import costs, metrics
from .agent import SystemConfig, TanjieAgent
from .modules import StructuralCausalModel, summarize_fork_diagnostics
from .intervention_consistency import (
    InterventionRecord, evaluate, gate_archive, records_digest,
    serialize_record)
from .env import GRID, MAX_STEPS, GridWorldEnv, make_agent_interface
from .rules import rule_type_diversity
from .types import Action, canonical_hash
from .run_registry import register_submission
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


def _heldout_ll(agent: TanjieAgent, env: GridWorldEnv) -> float:
    """评估方留出集对数似然（增量 17，探索效率维原始量）。

    留出集 = color×shape×mass×hidden 全组合（72 项），真值位移
    由回合规则集首条匹配 R1 的 k 决定（无匹配默认 1）；预测分布
    取智能体 SCM 计数口径（条件节点激活且计数充足时用条件计数，
    否则边际计数；不含隐藏后验混合、不收费——评估方只读快照，
    智能体不可见留出集与真值）。口径为诊断原始量，正式判定
    仍依协议 6.2/10.2 由评估方保管留出集。
    """
    from types import SimpleNamespace
    total, n = 0.0, 0
    scm = agent.scm
    for color in range(4):
        for shape in range(3):
            for mass in (1, 2, 3):
                counts = scm.displacement_counts.get((color, shape))
                if StructuralCausalModel.CONDITIONAL_NODE in scm.active_nodes:
                    cond = scm.conditional_counts.get((color, shape, mass))
                    if cond and sum(cond.values()) >= \
                            StructuralCausalModel.CONDITIONAL_MIN_COUNT:
                        counts = cond
                prior_dist = scm.pooled_prior_dist(color, shape) \
                    if StructuralCausalModel.POOLED_NODE in scm.active_nodes \
                    else None
                dist = StructuralCausalModel.dist_from_counts(
                    counts if counts is not None else _empty_counter(),
                    prior_dist=prior_dist)
                for hidden in (0, 1):
                    probe = SimpleNamespace(color=color, shape=shape,
                                            mass=mass, hidden=hidden)
                    true_k = 1
                    for r in env.rules:
                        if r.type == "R1" and r.matches(probe):
                            true_k = r.params["k"]
                            break
                    cat = str(max(-2, min(2, true_k)))
                    total += math.log(max(dist.get(cat, 1e-9), 1e-9))
                    n += 1
    return total / n if n else float("nan")


def _empty_counter():
    from collections import Counter
    return Counter()


def _detection_latency_by_step(step_losses: list[tuple[int, float]],
                               change_step: int, cap: int = 200):
    """变天发现时延（增量 17 修正口径）：按干预步号对齐。

    旧口径把 loss 序列下标当步号，配额前耗尽时序列长 40 <
    变天步 80-120，结构上永不触发。现：变更前最近 10 次干预
    loss 均值+2σ 为阈值，变更后连续 3 次干预 loss 超阈值的
    首个步号 - change_step 为时延；不足/未触发删失 cap。
    """
    pre = [ll for st, ll in step_losses if st < change_step][-10:]
    post = [(st, ll) for st, ll in step_losses if st >= change_step]
    if len(pre) < 2 or len(post) < 3:
        return cap, True
    threshold = statistics.mean(pre) + 2 * (statistics.pstdev(pre) or 1e-9)
    run = 0
    for i, (st, ll) in enumerate(post):
        run = run + 1 if ll > threshold else 0
        if run >= 3:
            return post[i - 2][0] - change_step, False
    return cap, True


def _action_share(episodes: list[dict], action: str) -> float:
    total = sum(b.get("n", 0) for e in episodes
                for b in e.get("outcome_by_action", {}).values())
    n = sum(e.get("outcome_by_action", {}).get(action, {}).get("n", 0)
            for e in episodes)
    return n / total if total else float("nan")


def _structural_diagnostics(agent: TanjieAgent, records: list[dict]) -> dict:
    changes = [r["structural_change"] for r in records
               if r.get("structural_change")]
    reasons: dict[str, int] = {}
    for c in changes:
        if not c.get("committed"):
            reasons[str(c.get("reason"))] = reasons.get(str(c.get("reason")), 0) + 1
    residuals = agent.scm.residual_history
    intervention = agent.scm.intervention_residuals()
    return {
        "plasticity_enabled": agent.plasticity.enabled,
        "diagnosis_triggers": len(changes),
        "commits": sum(1 for c in changes if c.get("committed")),
        "rejections_by_reason": reasons,
        "residual_history_len_total": len(residuals),
        # 残差来源分列（增量 45，S10 诊断先行）：触发只认
        # intervention，观察/预训练/未标注只登记不提交。
        "residual_counts_by_source":
            agent.scm.residual_counts_by_source(),
        "diagnosis_trigger_source": "intervention_only",
        "observation_residuals_registered_not_submitted":
            agent.scm.residual_counts_by_source()["observation"],
        "residual_mean_recent50": (
            statistics.mean(residuals[-50:]) if residuals else None),
        "residual_max_recent50": (max(residuals[-50:]) if residuals else None),
        "intervention_residual_mean_recent50": (
            statistics.mean(intervention[-50:])
            if intervention else None),
        "active_nodes": sorted(agent.scm.active_nodes),
    }


def _pool_fork_diagnostics(episodes: list[dict]) -> dict:
    """回合级分叉摘要池化为阶段摘要（增量 19）。"""
    forks = [e.get("arbitration_fork", {}) for e in episodes]
    n = sum(f.get("n", 0) for f in forks)
    agree = sum(f.get("agree", 0) for f in forks)
    n_fork = n - agree
    dims = ("information_gain", "coverage_novelty",
            "homeostatic_benefit", "cost")

    def _weighted(key, weight_key):
        total_w = sum(f.get(weight_key, 0) for f in forks)
        if not total_w:
            return None
        return sum((f.get(key) or 0.0) * f.get(weight_key, 0)
                   for f in forks) / total_w

    return {
        "n": n, "agree": agree,
        "agreement_rate": agree / n if n else None,
        "fork_causes": {
            cause: sum(f.get("fork_causes", {}).get(cause, 0)
                       for f in forks)
            for cause in ("scalar_pick_dominated",
                          "both_front_preference")},
        "front_size_mean": _weighted("front_size_mean", "n"),
        "amplitude_mean": _weighted("amplitude_mean", "n"),
        "fork_objective_diff_mean": {
            dim: (sum((f.get("fork_objective_diff_mean", {})
                       .get(dim) or 0.0)
                      * (f.get("n", 0) - f.get("agree", 0))
                      for f in forks) / n_fork if n_fork else None)
            for dim in dims},
        "fork_action_types": {
            mode: {act: sum(f.get("fork_action_types", {})
                            .get(mode, {}).get(act, 0) for f in forks)
                   for act in ("push", "toggle")}
            for mode in ("pareto", "scalar")},
    }


def _pooled_ece(episodes: list[dict]) -> dict:
    pairs = [p for e in episodes for p in e.get("confidence_pairs", [])]
    if not pairs:
        return {"ece_pooled": float("nan"),
                "ece_calibrated_pooled": float("nan"),
                "ece_pooled_n": 0,
                "ece_noise_floor_calibrated": float("nan")}
    raw = [p[0] for p in pairs]
    cal = [p[1] for p in pairs]
    correct = [bool(p[2]) for p in pairs]
    return {
        "ece_pooled": metrics.expected_calibration_error(raw, correct),
        "ece_calibrated_pooled":
            metrics.expected_calibration_error(cal, correct),
        "ece_pooled_n": len(pairs),
        "ece_noise_floor_calibrated": metrics.ece_noise_floor(cal),
    }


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
    heldout_ll_before = _heldout_ll(agent, env)
    records = []
    step_losses: list[tuple[int, float]] = []
    action_outcomes: dict[str, dict[str, list]] = {}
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
            step_losses.append((record["step"], ll))
            bucket = action_outcomes.setdefault(
                outcome.get("action_type", "unknown"),
                {"pred": [], "out": [], "conf": [], "cal": [], "correct": []})
            bucket["pred"].append(outcome["predicted_dist"])
            bucket["out"].append(outcome["displacement_category"])
            bucket["conf"].append(outcome["confidence"])
            bucket["cal"].append(outcome.get(
                "calibrated_confidence", outcome["confidence"]))
            bucket["correct"].append(outcome["correct"])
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
        # 池化 ECE 原始对（增量 27）：逐回合 n=40 的 ECE 估计量
        # 噪声地板约 0.17（metrics.ece_noise_floor），与 0.15 线
        # 同量级；阶段汇总据此算池化 ECE + 地板对照。评估方字段，
        # 智能体不可见；[原始置信度, 校准置信度, correct]。
        "confidence_pairs": [
            [c, cal, bool(ok)] for c, cal, ok in zip(
                confidences, calibrated_confidences, correct_flags)],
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
        # 探索效率维（增量 17，S8 补维）：留出 LL 提升/干预次数
        "heldout_ll_before": heldout_ll_before,
        "heldout_ll_after": _heldout_ll(agent, env),
        "exploration_efficiency": metrics.exploration_efficiency(
            heldout_ll_before, _heldout_ll(agent, env),
            env.interventions_used),
        "exploration_efficiency_scope": (
            "evaluator_heldout_grid72_marginal_counts_no_hidden_mixture"),
        # 按动作拆分诊断（增量 17）：toggle/push 分开看 Brier/ECE，
        # 防单一动作占比污染总指标判读
        "outcome_by_action": {
            act: {"n": len(b["out"]),
                  "share": len(b["out"]) / max(1, len(outcomes)),
                  "brier": metrics.brier_score(b["pred"], b["out"]),
                  "ece": metrics.expected_calibration_error(
                      b["conf"], b["correct"]),
                  "ece_calibrated": metrics.expected_calibration_error(
                      b["cal"], b["correct"]),
                  "accuracy": (sum(b["correct"]) / len(b["correct"])
                               if b["correct"] else float("nan")),
                  "mean_confidence": (sum(b["conf"]) / len(b["conf"])
                                      if b["conf"] else float("nan"))}
            for act, b in sorted(action_outcomes.items())},
        "intervention_steps": [st for st, _ in step_losses],
        "interventions_after_step80": sum(
            1 for st, _ in step_losses if st >= 80),
        "pacing_wait_steps": sum(
            1 for r in records if r.get("abstain_reason") == "pacing_reserve"),
        # 结构可塑性触发率诊断（增量 17，Mlin 三刀：C=F 先诊断）：
        # 诊断触发/尝试/提交/拒绝原因 + 残差分布，区分"从未触发"
        # 与"触发但沙盒拒绝"两种零贡献形态
        "structural_diagnostics": _structural_diagnostics(agent, records),
        # Pareto-标量同状态分叉诊断（增量 19）：对每次仲裁账本
        # 复算两模式选择（评估方只读、不收费、不改行为）；
        # 无仲裁路径（E/G）n=0。口径含其后不确定性弃权的步，
        # 测的是选择机制分叉而非执行构成。
        "arbitration_fork": summarize_fork_diagnostics([
            d for r in records if r.get("arbitration")
            for d in [agent.intrinsic.fork_diagnostic(
                r["arbitration"]["ledger"], r["arbitration"]["margin"],
                r["arbitration"]["exploration_amplitude"])]
            if d is not None]),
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
        latency, censored = _detection_latency_by_step(
            step_losses, env.shift_record["step"], cap=max_steps)
        result["detection_latency"] = latency
        result["detection_censored"] = censored
    return result


def run_experiment(system: str, master_seed: int = 0,
                   episodes_per_stage: int = 30, max_steps: int = MAX_STEPS,
                   carry_state: bool = True,
                   pretrain_samples: Optional[int] = None,
                   config_override: Optional[SystemConfig] = None) -> dict:
    """四关全流程。carry_state=True 为状态携带臂，False 为关间重置对照臂（协议 10.5）。

    config_override（增量 17）：消融臂以 dataclasses.replace 派生
    配置注入（如 C-覆盖关），系统名仍记原名+调用方标注；正式
    八系统口径不传此参。
    """
    def _build(seed):
        if config_override is not None:
            return TanjieAgent(config_override, seed=seed)
        return build_agent(system, seed=seed)
    agent = _build(derive_seed(master_seed, system, "agent"))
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
            agent = _build(derive_seed(master_seed, system, stage))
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
            # 池化 ECE（增量 27，诊断口径）：跨回合合并置信度对后
            # 同十箱等频定义；ece_noise_floor 为完美校准下同 n/
            # 同置信度分布的估计量期望地板。逐回合中位数口径保留
            # 不变，两口径并列报告，正式判定用哪一口径待 v1.4
            # 附录冻结写明（不得事后挑低者）。
            **_pooled_ece(metric_eps),
            "abstention_rate_mean": (
                sum(e["abstention_rate"] for e in episodes) / len(episodes)
                if episodes else 0.0),
            "energy_total": sum(e["energy_used"] for e in episodes),
            "energy_ledger_total": {
                cat: sum(e["energy_ledger"][cat] for e in episodes)
                for cat in ("action", "compute", "rollback", "consolidation")},
            "interventions_total": sum(e["interventions"] for e in episodes),
            # 探索效率/动作构成/结构触发汇总（增量 17）
            "exploration_efficiency_median": _median_or_nan(
                [e.get("exploration_efficiency", float("nan"))
                 for e in metric_eps]),
            "toggle_share": _action_share(episodes, "toggle"),
            "push_share": _action_share(episodes, "push"),
            "interventions_after_step80_mean": (
                sum(e.get("interventions_after_step80", 0)
                    for e in episodes) / len(episodes) if episodes else 0.0),
            "structural_triggers_total": sum(
                e.get("structural_diagnostics", {}).get(
                    "diagnosis_triggers", 0) for e in episodes),
            "structural_commits_total": sum(
                e.get("structural_diagnostics", {}).get("commits", 0)
                for e in episodes),
            # 分叉诊断阶段聚合（增量 19）：回合级计数池化，
            # 牺牲维均值按分叉数加权
            "arbitration_fork": _pool_fork_diagnostics(episodes),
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
            # 观察关专项汇总（增量 27，S10 核对）：F1 均值、陈述
            # 非空率、探针 Brier 均值。观察期世界静止且探针真值
            # 不回流智能体，未预训练系统陈述恒空、探针恒先验，
            # 三字段并列使 S10 触发形态可机检、不靠人工翻回合。
            entry["rule_statement_f1_mean"] = (
                sum(f1s) / len(f1s) if f1s else None)
            entry["rule_statement_nonempty_rate"] = (
                sum(1 for e in episodes if e.get("rule_statement"))
                / len(episodes) if episodes else None)
            entry["probe_brier_mean"] = (
                sum(probe_briers) / len(probe_briers)
                if probe_briers else None)
            entry["probe_count_total"] = sum(
                e.get("probe_count", 0) for e in episodes)
            # S10 降级标注机检（增量 45，增量 35 定夺 (b)+(i)）：
            # 观察维只测先验/预训练存量、不作学习证据、不进六维
            # 判定；观察残差只登记不触发结构提交。正式判定报告
            # 引用观察数时必须带此口径（decision.py 同步）。
            entry["observation_dimension"] = {
                "s10_status": "downgraded_label_only",
                "learning_evidence": False,
                "scope": "prior_or_pretrain_stock_only",
                "in_six_dimension_verdict": False,
                "diagnosis_first":
                    "observation_residuals_registered_not_submitted",
                "structural_commits_in_observe": sum(
                    e.get("structural_diagnostics", {}).get(
                        "commits", 0) for e in episodes),
            }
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
        # O3 门控留档（增量 39）：每次运行工件携带变量审计与
        # do 声称机检依据；只留档，不改变预测/判定路径。
        "o3_gate_archive": gate_archive(),
        "tuning_log": [],
        "compute_cost_config_version": costs.COMPUTE_COST_CONFIG_VERSION,
        "compute_cost_config_hash": costs.compute_cost_config_hash(),
        "protocol_version": "tanjie-minimal-experiment-protocol-v1.3",
    }


def write_artifacts(result: dict, out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"run-{result['system']}-seed{result['master_seed']}.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str),
                    encoding="utf-8")
    return path


# ---------- 增量 42：held/position 真实送测（O3 三子测试） ----------
# 有界段 41–55 第 2 个增量。协议事前写死在本常量（改种子/context
# 分格/目标选择/非后代清单 = 改定义，须留痕并计调参账；本增量
# 未扫种子、未调阈值，调参累计仍 24/50）：
# - context = 回合标识 episode-{seed}，种子为已登记试点种子
#   0/1/2/3（与正式种子不相交），不合并/拆分 context；
# - 每回合每 do 值 4 次（满足 min_per_context=4），4 回合共
#   每 do 值 16 次（满足 min_per_value=8）；
# - outcome 用环境真值位移（env.objects 前后快照），不用内部估计；
# - 非后代预注册 target_color/shape/mass：env 全部动作与规则
#   只移动物体/切换 held/排延迟，无任何路径改写属性，故三者
#   对 do(held)/do(position) 无因果路径（声明依据，非事后挑选）；
# - 记录由本 runner 函数在 env.step 同步产生，provenance 绑定
#   回合审计日志步号与真值快照，工件带整体摘要；
#   verify_o3_probe_artifact 可独立复核，篡改记录/快照/审计
#   任一处即点名不一致。合成记录不经此链不算送测证据。

def _probe_binding_status() -> dict:
    """工件链绑定状态（增量 44，Mlin 审查补述）。

    已关（工件内一致性）：每条 provenance 带 runner_chain
    （run_id + episode_seed + episode_id/context + 协议哈希 +
    initial_state_hash + audit_steps + record_digest），verify
    逐条核对与所在回合/工件一致；同一审计步被两条记录重用
    （工件内重放）、把记录借到另一回合（跨回合借记录）、
    报告记录与 provenance 记录集合不一致，均具名拒绝——即使
    篡改者重算 artifact_digest 也过不了（stated case 钉住）。
    整份重放（增量 45，Mlin 审查并入）：submit_probe_artifact
    提交时把 run_id + artifact_digest 登记进 append-only 哈希链
    登记表（tanjie/run_registry.py），同一 run_id 或同一 digest
    重复提交具名拒绝——整份照抄、换 run_id 重放、冒用 run_id
    均过不了。verify 本身保持纯复核不登记（可重复核验）。
    未关（如实标注）：无签名密钥，伪造工件抢先首次登记仍可
    入表；登记表整体删除/替换后旧工件可重新登记。登记只
    证明首次提交唯一性，不证明来源真实性。
    """
    return {
        "run_id_bound": True,
        "seed_episode_bound": True,
        "within_artifact_replay_closed": True,
        "cross_episode_borrowing_closed": True,
        "cross_run_replay_registry":
            "implemented_submission_registry_duplicate_rejected",
        "whole_artifact_replay_closed_on_submission": True,
        "authenticity": "registry_uniqueness_only_no_secret",
    }


def _verify_probe_binding(artifact: dict, artifact_name: str,
                          problems: list) -> None:
    """工件链绑定复核（增量 44）：run_id/种子/回合标识逐条核。

    抓三类借用：①记录借到另一回合（chain 的 seed/episode_id
    与所在回合不符、record context 与回合不符）；②工件内
    重放（同一审计步被多条 provenance 重用、回合 seed/context
    重复）；③报告与 provenance 记录集合不一致（报告里塞
    provenance 没有的记录、或反之）。不依赖 artifact_digest：
    篡改后重算摘要仍被点名。
    """
    run_id = artifact.get("run_id")
    if not isinstance(run_id, str) or not run_id:
        problems.append("run_id_missing")
    seen_contexts, seen_steps = set(), set()
    provenance_records = []
    for ep in artifact.get("episodes", []):
        context, seed = ep.get("context"), ep.get("seed")
        if context != f"episode-{seed}":
            problems.append(f"{context}:episode_id_seed_mismatch")
        if context in seen_contexts:
            problems.append(f"{context}:duplicate_episode_replay")
        seen_contexts.add(context)
        audit_steps = [a.get("step") for a in ep.get("audit_log", [])]
        if len(audit_steps) != len(set(audit_steps)):
            problems.append(f"{context}:duplicate_audit_step")
        for prov in ep.get("provenance", []):
            provenance_records.append(prov.get("record"))
            chain = prov.get("runner_chain") or {}
            steps = [s.get("step") for s in prov.get("steps", [])]
            rec = prov.get("record") or {}
            if (chain.get("artifact") != artifact_name
                    or chain.get("protocol_id") != artifact.get(
                        "protocol", {}).get("protocol_id")
                    or chain.get("protocol_hash") != artifact.get(
                        "protocol_hash")
                    or chain.get("run_id") != run_id
                    or chain.get("episode_seed") != seed
                    or chain.get("episode_id") != context
                    or chain.get("initial_state_hash") != ep.get(
                        "initial_state_hash")
                    or chain.get("audit_steps") != steps
                    or chain.get("record_digest") != records_digest(
                        [rec])):
                problems.append(f"{context}:runner_chain_mismatch")
            if prov.get("context") != context or rec.get(
                    "context") != context:
                problems.append(
                    f"{context}:cross_episode_record_borrowing")
            if rec.get("target") != prov.get("variable"):
                problems.append(f"{context}:record_variable_mismatch")
            for step in steps:
                key = (context, step)
                if key in seen_steps:
                    problems.append(
                        f"{context}:step{step}_replayed_across_records")
                seen_steps.add(key)
    report_records = [rec for report in artifact.get("reports", [])
                      for rec in report.get("records", [])]
    def _bag(records):
        return sorted(json.dumps(r, sort_keys=True, ensure_ascii=False)
                      for r in records)
    if _bag(provenance_records) != _bag(report_records):
        problems.append("reports_provenance_record_mismatch")


def submit_probe_artifact(artifact: dict,
                          registry_path=None) -> dict:
    """提交 probe 工件：先独立复核、再登记 run_id 全局唯一。

    复核不过不登记（坏工件不占 run_id）；复核过但 run_id 或
    artifact_digest 已登记（整份重放/冒用）抛
    DuplicateSubmissionError 具名拒绝。返回复核结果 + 登记条目。
    """
    name = artifact.get("artifact")
    if name == "o3_held_position_probe":
        result = verify_o3_probe_artifact(artifact)
    elif name == "o3_mass_probe":
        result = verify_o3_mass_probe_artifact(artifact)
    else:
        raise ValueError(f"未知 probe 工件类型: {name!r}，不登记")
    if not result["ok"]:
        return {**result, "registered": False,
                "registry_entry": None}
    entry = register_submission(
        artifact.get("run_id"), name,
        artifact.get("artifact_digest"),
        protocol_hash=artifact.get("protocol_hash"),
        registry_path=registry_path)
    return {**result, "registered": True, "registry_entry": entry}


O3_PROBE_PROTOCOL = {
    "protocol_id": "o3-held-position-probe-v1",
    "seeds": [0, 1, 2, 3],
    "context": "episode-{seed}（回合标识，不合并/拆分）",
    "trials_per_do_value_per_episode": 4,
    "target_selection": (
        "按 id 升序首个合格物体：原格 A 整列上方无物体（防 R3"
        "间隙闭合落入 A）、A drop 稳定、东邻格 B 空且 B 整列上方"
        "无物体、B drop 稳定、B 与 A 同左右半区，且任一 R4 规则"
        "不因 target held 状态切换而边沿触发（初始状态判定）；"
        "无合格目标的回合具名排除、不换种子补位。声称范围限于"
        "满足此资格的目标，不外推到被压/被支撑等情形"),
    "held_do": "do(True)=lift；do(False)=drop 回原格 A",
    "position_do": (
        "position 以原格 A 为坐标原点：do((1,0))=lift 后 drop 到"
        "东邻格 B，do((0,0))=lift 后 drop 回 A（交替序）；绝对格"
        "跨回合不同、不可比，故 do 值用相对偏移原值"),
    "outcome": (
        "held/position 均为 do 操作前后环境真值位移 (dx,dy)"
        "（position 自 lift 前位置计），原值不合并类别"),
    "non_descendants_preregistered": [
        "target_color", "target_shape", "target_mass"],
    "non_descendant_rationale": (
        "env 动作与 R1–R7 只移动物体/切换 held/排延迟，无路径"
        "改写 color/shape/mass"),
    "runner_chain_fields": [
        "artifact", "protocol_id", "protocol_hash", "run_id",
        "episode_seed", "episode_id", "initial_state_hash",
        "audit_steps", "record_digest"],
    "thresholds": "intervention_consistency.THRESHOLDS 先验线，未改",
}


def _o3_occupied(env: GridWorldEnv, x: int, y: int) -> bool:
    return any(o.x == x and o.y == y and not o.held for o in env.objects)


def _o3_drop_stable(env: GridWorldEnv, x: int, y: int) -> bool:
    """drop 到 (x,y) 后不因 R3 间隙闭合下落（初始状态判定）。"""
    return (y == GRID - 1 or _o3_occupied(env, x, y + 1)
            or not any(o.x == x and o.y > y and not o.held
                       for o in env.objects))


def _select_o3_probe_target(env: GridWorldEnv):
    """按预注册规则选 target 与相邻格 B；无合格者返回 None。"""
    for obj in sorted(env.objects, key=lambda o: o.id):
        if any(q.x == obj.x and q.y < obj.y and not q.held
               for q in env.objects):
            continue  # 整列上方有物体：R3 间隙闭合可能落入 A
        if not _o3_drop_stable(env, obj.x, obj.y):
            continue
        r4_edge = False
        for rule in env.rules:
            if rule.type != "R4":
                continue
            zone, theta = rule.params["zone"], rule.params["theta"]
            in_zone = (obj.x < GRID // 2) if zone == "left" \
                else (obj.x >= GRID // 2)
            mass_with = sum(
                q.mass for q in env.objects if not q.held and (
                    (q.x < GRID // 2) if zone == "left"
                    else (q.x >= GRID // 2)))
            mass_without = mass_with - (obj.mass if in_zone else 0)
            if mass_without < theta <= mass_with:
                r4_edge = True
        if r4_edge:
            continue
        for dx, dy in ((1, 0),):  # B 恒东邻：do 偏移值跨回合可比
            bx, by = obj.x + dx, obj.y + dy
            if not (0 <= bx < GRID and 0 <= by < GRID):
                continue
            if (bx < GRID // 2) != (obj.x < GRID // 2):
                continue
            if _o3_occupied(env, bx, by):
                continue
            if any(q.x == bx and q.y < by and not q.held
                   for q in env.objects):
                continue  # B 整列上方有物体：同防间隙闭合占格
            if not _o3_drop_stable(env, bx, by):
                continue
            return obj, (obj.x, obj.y), (bx, by)
    return None


def _o3_truth(env: GridWorldEnv, obj_id: int) -> dict:
    o = next(q for q in env.objects if q.id == obj_id)
    return {"x": o.x, "y": o.y, "held": o.held, "color": o.color,
            "shape": o.shape, "mass": o.mass}


def run_o3_held_position_probe(
        seeds: Optional[list[int]] = None,
        run_id: Optional[str] = None) -> dict:
    """held/position 真实送测：记录由 runner 工件链同步产生。

    每回合在真实 env（采样规则集照常生效）上执行 lift/drop
    序列，outcome/observed/非后代全部取 env 真值快照；报告经
    evaluate 三子测试后并入 gate_archive。动作失败不隐藏：
    记录照常生成、compliance 按真值计，失败进 provenance。
    """
    seeds = list(O3_PROBE_PROTOCOL["seeds"] if seeds is None else seeds)
    run_id = run_id or uuid.uuid4().hex
    protocol_hash = canonical_hash(O3_PROBE_PROTOCOL)
    trials = O3_PROBE_PROTOCOL["trials_per_do_value_per_episode"]
    episodes, held_records, position_records = [], [], []
    for seed in seeds:
        env = GridWorldEnv(stage="intervene")
        env.reset(seed=seed, rule_set_id=f"o3-probe-{seed}")
        context = f"episode-{seed}"
        initial_hash = canonical_hash({
            "rules": [(r.rule_id, r.type, r.predicate, r.params)
                      for r in env.rules],
            "objects": [(o.id, o.x, o.y, o.color, o.shape, o.mass,
                         o.hidden) for o in env.objects]})
        selected = _select_o3_probe_target(env)
        if selected is None:
            episodes.append({
                "seed": seed, "context": context,
                "initial_state_hash": initial_hash,
                "excluded": "no_eligible_target：无合格目标，具名排除"
                            "不换种子补位",
                "audit_log": [], "provenance": []})
            continue
        target, cell_a, cell_b = selected
        provenance: list[dict] = []

        def _step(action: Action) -> dict:
            before = _o3_truth(env, target.id)
            env.step(action)
            audit = env.audit_log[-1]
            return {"action": action.to_dict(), "step": audit.step,
                    "error": audit.error, "before": before,
                    "after": _o3_truth(env, target.id)}

        def _record(variable, do_value, observed, outcome, steps):
            rec = InterventionRecord(
                target=variable, do_value=do_value,
                observed_value=observed, context=context,
                outcome=outcome,
                non_descendants={
                    "target_color": steps[-1]["after"]["color"],
                    "target_shape": steps[-1]["after"]["shape"],
                    "target_mass": steps[-1]["after"]["mass"]})
            serialized = serialize_record(rec)
            provenance.append({
                "variable": variable, "context": context,
                "target_id": target.id,
                "record": serialized, "steps": steps,
                "outcome_source": "env_truth_snapshot",
                # 工件链绑定（增量 44 补齐，held/position 此前
                # 无 runner_chain）：run_id+种子+回合标识逐条绑。
                "runner_chain": {
                    "artifact": "o3_held_position_probe",
                    "protocol_id": O3_PROBE_PROTOCOL["protocol_id"],
                    "protocol_hash": protocol_hash,
                    "run_id": run_id,
                    "episode_seed": seed,
                    "episode_id": context,
                    "initial_state_hash": initial_hash,
                    "audit_steps": [s["step"] for s in steps],
                    "record_digest": records_digest([serialized]),
                }})
            return rec

        for _ in range(trials):
            steps = [_step(Action("lift", obj_id=target.id))]
            after = steps[-1]["after"]
            held_records.append(_record(
                "held", True, after["held"],
                (after["x"] - steps[-1]["before"]["x"],
                 after["y"] - steps[-1]["before"]["y"]), steps))
            steps = [_step(Action("drop", obj_id=target.id, cell=cell_a))]
            after = steps[-1]["after"]
            held_records.append(_record(
                "held", False, after["held"],
                (after["x"] - steps[-1]["before"]["x"],
                 after["y"] - steps[-1]["before"]["y"]), steps))
        for _ in range(trials):
            for cell in (cell_b, cell_a):
                steps = [_step(Action("lift", obj_id=target.id)),
                         _step(Action("drop", obj_id=target.id,
                                      cell=cell))]
                after = steps[-1]["after"]
                before = steps[0]["before"]
                position_records.append(_record(
                    "position",
                    (cell[0] - cell_a[0], cell[1] - cell_a[1]),
                    (after["x"] - cell_a[0], after["y"] - cell_a[1]),
                    (after["x"] - before["x"],
                     after["y"] - before["y"]), steps))
        episodes.append({
            "seed": seed, "context": context,
            "initial_state_hash": initial_hash,
            "target_id": target.id, "cell_a": list(cell_a),
            "cell_b": list(cell_b),
            "rule_types": [r.type for r in env.rules],
            "interventions_used": env.interventions_used,
            "audit_log": [a.to_dict() for a in env.audit_log],
            "provenance": provenance})
    reports = [evaluate("held", held_records),
               evaluate("position", position_records)]
    artifact = {
        "artifact": "o3_held_position_probe",
        "run_id": run_id,
        "binding_status": _probe_binding_status(),
        "protocol": dict(O3_PROBE_PROTOCOL),
        "protocol_hash": protocol_hash,
        "episodes": episodes,
        "reports": reports,
        "o3_gate_archive": gate_archive(reports),
        "note": ("记录由 runner 在 env.step 同步产生并绑定审计日志"
                 "与真值快照；held/position 通过只证明其 do 接口"
                 "一致性，不证明 SCM 条件变量可 do，O3 未关闭"),
    }
    artifact["artifact_digest"] = canonical_hash(artifact)
    return artifact


def verify_o3_probe_artifact(artifact: dict) -> dict:
    """独立复核送测工件：摘要/协议/审计步/真值快照/报告重算。

    任一处不一致具名列入 problems，ok=False；不采信工件自报
    verdict，报告经 gate_archive 从记录重算（增量 40 纪律）。
    """
    problems: list[str] = []
    body = {k: v for k, v in artifact.items()
            if k != "artifact_digest"}
    if artifact.get("artifact_digest") != canonical_hash(body):
        problems.append("artifact_digest_mismatch")
    if artifact.get("protocol_hash") != canonical_hash(
            artifact.get("protocol")):
        problems.append("protocol_hash_mismatch")
    _verify_probe_binding(artifact, "o3_held_position_probe", problems)
    for ep in artifact.get("episodes", []):
        audit_by_step = {a["step"]: a for a in ep.get("audit_log", [])}
        for prov in ep.get("provenance", []):
            for step in prov["steps"]:
                audit = audit_by_step.get(step["step"])
                if audit is None:
                    problems.append(
                        f"{ep['context']}:step{step['step']}_not_in_audit")
                elif audit["action"] != step["action"]:
                    problems.append(
                        f"{ep['context']}:step{step['step']}_action_mismatch")
            rec = prov["record"]
            after = prov["steps"][-1]["after"]
            nd = rec["non_descendants"]
            if (nd["target_color"][1] != after["color"]
                    or nd["target_shape"][1] != after["shape"]
                    or nd["target_mass"][1] != after["mass"]):
                problems.append(
                    f"{ep['context']}:{prov['variable']}"
                    "_non_descendant_snapshot_mismatch")
    recomputed = gate_archive(artifact.get("reports", []))
    if recomputed["do_claims_allowed"] != artifact.get(
            "o3_gate_archive", {}).get("do_claims_allowed"):
        problems.append("do_claims_allowed_mismatch")
    if recomputed["rejected_reports"]:
        problems.append("reports_rejected_on_recompute")
    return {"ok": not problems, "problems": problems,
            "do_claims_allowed": recomputed["do_claims_allowed"]}


def write_o3_probe_artifact(artifact: dict,
                            out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "o3-held-position-probe.json"
    path.write_text(json.dumps(artifact, ensure_ascii=False, indent=2,
                               default=str), encoding="utf-8")
    return path


# ---------- 增量 43：mass 真 do 接口送测（O3 三子测试） ----------
# 有界段 41–55 第 3 个增量。mass 经 adjust_mass 加减负重获得
# 真 do 接口（只改质量档 1–3，R4/push/lift 代价按新质量结算，
# 见 env._execute）。协议事前写死在本常量（改种子/context 分格/
# 目标选择/非后代清单/outcome 口径 = 改定义，须留痕并计调参
# 账；本增量未扫种子、未调阈值，调参累计仍 24/50）：
# - context = 回合标识 episode-{seed}，种子为已登记试点种子
#   0/1/2/3（与正式种子不相交），不合并/拆分 context；
# - do 值 {1, 3} 交替（3 先行），每回合每 do 值 4 次、4 回合
#   共每 do 值 16 条（满足 min_per_context=4/min_per_value=8）；
# - outcome 用环境真值：do 后 lift 目标的审计代价（3+新质量，
#   代价引擎按新质量结算的真值读数），不用内部估计；observed
#   为 adjust 后 env 真值质量档；
# - 非后代预注册 target_color/shape/held/position（adjust 后
#   真值快照）：adjust_mass 只写质量档，R1/R2/R3/R5/R6/R7 无
#   路径改写四者；R4 可经区域总质量移动 effect_color 物体，
#   故资格规则排除 R4 边沿可达目标（见 target_selection），
#   声称范围限于该资格，不外推 R4 边沿情形（R4 按新质量
#   结算本身由 tests/test_increment43.py 构造 stated case 钉住）；
# - 记录由本 runner 函数在 env.step 同步产生，provenance 带
#   runner_chain 字段绑定工件链：artifact 名、protocol_id/
#   protocol_hash、episode 种子与 initial_state_hash、审计步号
#   清单、单条记录摘要；工件带整体摘要，
#   verify_o3_mass_probe_artifact 独立复核，篡改记录/快照/
#   审计/链字段/自报 verdict 任一处具名不一致。合成记录不经
#   此链不算送测证据（增量 40 边界）。
O3_MASS_PROBE_PROTOCOL = {
    "protocol_id": "o3-mass-probe-v1",
    "seeds": [0, 1, 2, 3],
    "context": "episode-{seed}（回合标识，不合并/拆分）",
    "trials_per_do_value_per_episode": 4,
    "do_values": [3, 1],
    "do_interface": (
        "adjust_mass 加减负重：只改目标质量档为 do 值（1/3），"
        "不触 color/shape/hidden/位置/held；R4 区域总质量与 "
        "push/lift 代价按新质量结算"),
    "target_selection": (
        "按 id 升序首个合格物体：原格 A 整列上方无物体（lift 后"
        "无 R3 倒塌落入 A）、A drop 稳定，且任一 R4 规则在目标"
        "质量取最大值 3 时区域总质量仍 < theta（probe 内 R4 "
        "边沿不可达，position 非后代声明在此资格范围内成立）；"
        "无合格目标的回合具名排除、不换种子补位。声称范围限于"
        "满足此资格的目标，不外推 R4 边沿/被压等情形"),
    "trial_sequence": (
        "adjust_mass(do) -> lift（outcome 读数）-> drop 回原格 A；"
        "do 值 3/1 交替"),
    "outcome": (
        "do 后 lift 目标的审计代价真值（3+新质量档），原值不"
        "合并类别；observed 为 adjust 后 env 真值质量档"),
    "non_descendants_preregistered": [
        "target_color", "target_shape", "target_held",
        "target_position"],
    "non_descendant_rationale": (
        "adjust_mass 只写质量档；其余规则无路径改写 color/"
        "shape/held，position 仅 R4 边沿可移动而资格规则已排除"
        "边沿可达"),
    "runner_chain_fields": [
        "artifact", "protocol_id", "protocol_hash", "run_id",
        "episode_seed", "episode_id", "initial_state_hash",
        "audit_steps", "record_digest"],
    "thresholds": "intervention_consistency.THRESHOLDS 先验线，未改",
}


def _select_o3_mass_probe_target(env: GridWorldEnv):
    """按预注册规则选 mass 送测 target；无合格者返回 None。"""
    for obj in sorted(env.objects, key=lambda o: o.id):
        if obj.held:
            continue
        if any(q.x == obj.x and q.y < obj.y and not q.held
               for q in env.objects):
            continue  # 整列上方有物体：lift 后 R3 可能落入 A
        if not _o3_drop_stable(env, obj.x, obj.y):
            continue
        r4_reachable = False
        for rule in env.rules:
            if rule.type != "R4":
                continue
            zone, theta = rule.params["zone"], rule.params["theta"]
            total_max = sum(
                (3 if q.id == obj.id else q.mass)
                for q in env.objects if not q.held and (
                    (q.x < GRID // 2) if zone == "left"
                    else (q.x >= GRID // 2)))
            if total_max >= theta:
                r4_reachable = True
        if r4_reachable:
            continue
        return obj, (obj.x, obj.y)
    return None


def run_o3_mass_probe(seeds: Optional[list[int]] = None,
                      run_id: Optional[str] = None) -> dict:
    """mass 真实送测：记录由 runner 工件链同步产生。

    每回合在真实 env（采样规则集照常生效）上执行
    adjust_mass/lift/drop 序列，observed/outcome/非后代全部取
    env 真值快照与审计代价；报告经 evaluate 三子测试后并入
    gate_archive，三子测试全 pass 才放行 mass do 声称。动作
    失败不隐藏：记录照常生成、compliance 按真值计，失败进
    provenance。
    """
    seeds = list(O3_MASS_PROBE_PROTOCOL["seeds"]
                 if seeds is None else seeds)
    trials = O3_MASS_PROBE_PROTOCOL["trials_per_do_value_per_episode"]
    run_id = run_id or uuid.uuid4().hex
    protocol_hash = canonical_hash(O3_MASS_PROBE_PROTOCOL)
    episodes, mass_records = [], []
    for seed in seeds:
        env = GridWorldEnv(stage="intervene")
        env.reset(seed=seed, rule_set_id=f"o3-mass-probe-{seed}")
        context = f"episode-{seed}"
        initial_hash = canonical_hash({
            "rules": [(r.rule_id, r.type, r.predicate, r.params)
                      for r in env.rules],
            "objects": [(o.id, o.x, o.y, o.color, o.shape, o.mass,
                         o.hidden) for o in env.objects]})
        selected = _select_o3_mass_probe_target(env)
        if selected is None:
            episodes.append({
                "seed": seed, "context": context,
                "initial_state_hash": initial_hash,
                "excluded": "no_eligible_target：无合格目标，具名排除"
                            "不换种子补位",
                "audit_log": [], "provenance": []})
            continue
        target, cell_a = selected
        provenance: list[dict] = []

        def _step(action: Action) -> dict:
            before = _o3_truth(env, target.id)
            env.step(action)
            audit = env.audit_log[-1]
            return {"action": action.to_dict(), "step": audit.step,
                    "error": audit.error, "cost": audit.cost,
                    "rule_firings": list(audit.rule_firings),
                    "before": before,
                    "after": _o3_truth(env, target.id)}

        for _ in range(trials):
            for do_value in O3_MASS_PROBE_PROTOCOL["do_values"]:
                steps = [
                    _step(Action("adjust_mass", obj_id=target.id,
                                 mass_value=do_value)),
                    _step(Action("lift", obj_id=target.id)),
                    _step(Action("drop", obj_id=target.id,
                                 cell=cell_a)),
                ]
                adjusted = steps[0]["after"]
                rec = InterventionRecord(
                    target="mass", do_value=do_value,
                    observed_value=adjusted["mass"], context=context,
                    outcome=steps[1]["cost"],
                    non_descendants={
                        "target_color": adjusted["color"],
                        "target_shape": adjusted["shape"],
                        "target_held": adjusted["held"],
                        "target_position": (adjusted["x"],
                                            adjusted["y"])})
                serialized = serialize_record(rec)
                provenance.append({
                    "variable": "mass", "context": context,
                    "target_id": target.id,
                    "record": serialized, "steps": steps,
                    "outcome_source": "env_truth_snapshot+audit_cost",
                    # 送测记录绑 runner 工件链字段（增量 43 补述）：
                    # 记录出自哪份工件/哪版协议/哪回合初始状态/
                    # 哪些审计步，及单条记录摘要，均可独立复核。
                    "runner_chain": {
                        "artifact": "o3_mass_probe",
                        "protocol_id":
                            O3_MASS_PROBE_PROTOCOL["protocol_id"],
                        "protocol_hash": protocol_hash,
                        "run_id": run_id,
                        "episode_seed": seed,
                        "episode_id": context,
                        "initial_state_hash": initial_hash,
                        "audit_steps": [s["step"] for s in steps],
                        "record_digest": records_digest([serialized]),
                    }})
                mass_records.append(rec)
        episodes.append({
            "seed": seed, "context": context,
            "initial_state_hash": initial_hash,
            "target_id": target.id, "cell_a": list(cell_a),
            "rule_types": [r.type for r in env.rules],
            "interventions_used": env.interventions_used,
            "audit_log": [a.to_dict() for a in env.audit_log],
            "provenance": provenance})
    reports = [evaluate("mass", mass_records)]
    artifact = {
        "artifact": "o3_mass_probe",
        "run_id": run_id,
        "binding_status": _probe_binding_status(),
        "protocol": dict(O3_MASS_PROBE_PROTOCOL),
        "protocol_hash": protocol_hash,
        "episodes": episodes,
        "reports": reports,
        "o3_gate_archive": gate_archive(reports),
        "note": ("记录由 runner 在 env.step 同步产生并绑定审计日志、"
                 "真值快照与 runner_chain 字段；mass 通过只证明其 "
                 "do 接口一致性（资格目标范围内），不证明 "
                 "color/shape/hidden 可 do，O3 未关闭"),
    }
    artifact["artifact_digest"] = canonical_hash(artifact)
    return artifact


def verify_o3_mass_probe_artifact(artifact: dict) -> dict:
    """独立复核 mass 送测工件：摘要/协议/审计步/真值快照/链字段。

    任一处不一致具名列入 problems，ok=False；不采信工件自报
    verdict，报告经 gate_archive 从记录重算（增量 40 纪律）。
    """
    problems: list[str] = []
    body = {k: v for k, v in artifact.items()
            if k != "artifact_digest"}
    if artifact.get("artifact_digest") != canonical_hash(body):
        problems.append("artifact_digest_mismatch")
    if artifact.get("protocol_hash") != canonical_hash(
            artifact.get("protocol")):
        problems.append("protocol_hash_mismatch")
    _verify_probe_binding(artifact, "o3_mass_probe", problems)
    for ep in artifact.get("episodes", []):
        audit_by_step = {a["step"]: a for a in ep.get("audit_log", [])}
        for prov in ep.get("provenance", []):
            for step in prov["steps"]:
                audit = audit_by_step.get(step["step"])
                if audit is None:
                    problems.append(
                        f"{ep['context']}:step{step['step']}_not_in_audit")
                elif audit["action"] != step["action"] \
                        or audit["cost"] != step["cost"]:
                    problems.append(
                        f"{ep['context']}:step{step['step']}_audit_mismatch")
            rec = prov["record"]
            adjusted = prov["steps"][0]["after"]
            if rec["observed_value"][1] != adjusted["mass"]:
                problems.append(
                    f"{ep['context']}:observed_mass_snapshot_mismatch")
            if rec["outcome"][1] != prov["steps"][1]["cost"]:
                problems.append(
                    f"{ep['context']}:outcome_cost_mismatch")
            nd = rec["non_descendants"]
            if (nd["target_color"][1] != adjusted["color"]
                    or nd["target_shape"][1] != adjusted["shape"]
                    or nd["target_held"][1] != adjusted["held"]
                    or tuple(v[1] for v in nd["target_position"][1])
                    != (adjusted["x"], adjusted["y"])):
                problems.append(
                    f"{ep['context']}:non_descendant_snapshot_mismatch")
    recomputed = gate_archive(artifact.get("reports", []))
    if recomputed["do_claims_allowed"] != artifact.get(
            "o3_gate_archive", {}).get("do_claims_allowed"):
        problems.append("do_claims_allowed_mismatch")
    if recomputed["rejected_reports"]:
        problems.append("reports_rejected_on_recompute")
    return {"ok": not problems, "problems": problems,
            "do_claims_allowed": recomputed["do_claims_allowed"]}


def write_o3_mass_probe_artifact(artifact: dict,
                                 out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "o3-mass-probe.json"
    path.write_text(json.dumps(artifact, ensure_ascii=False, indent=2,
                               default=str), encoding="utf-8")
    return path
