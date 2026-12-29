"""智能体组装与学习循环状态机（规格 2.2、协议第 3 节）。

状态机：OBSERVE→PREDICT→SELECT_INTERVENTION→ACT/ABSTAIN→ATTRIBUTE→UPDATE
→CONSOLIDATE/STRUCTURAL_CHANGE→SANDBOX_VALIDATE→COMMIT/ROLLBACK→EVALUATE
八个系统版本差异仅在模块开关（systems.py 配置）。

审查修复 A/4/5/6：
- act 只接收窄接口 AgentInterface（env.make_agent_interface），
  结构上不可达规则集/审计/隐藏类别；
- 每步计算能耗按 costs.py 约定常数折算，经接口记入环境总账
  （compute/rollback/consolidation 分类）并参与回合内预算强制；
- 结构可塑性走真实沙盒留出验证，拒绝回滚收费进总账；
- 不确定性弃权可触发且弃权率前缀配额 ≤30% 强制；
- 非干预步登记反事实探针预测，评估方侧评分（观察关有分数）。
"""
from __future__ import annotations

import math
import random
import statistics
import dataclasses
from dataclasses import dataclass
from typing import Optional

from . import modules as M
from .env import MAX_INTERVENTIONS, AgentInterface, make_agent_interface
from .types import Action, Observation, PredictionDistribution


@dataclass
class SystemConfig:
    """系统版本组装配置：模块开关（协议第 3 节、10.3、10.5）。"""

    name: str
    can_intervene: bool = True
    intrinsic_motivation: bool = True
    structural_plasticity: bool = True
    homeostasis: bool = True
    random_intervention: bool = False
    greedy_info_gain: bool = False  # G 基线：信息增益贪心
    # 覆盖驱动探索（增量 7，ntps-proto M5）：状态-动作覆盖新颖度
    # 与信息增益并列评分。增量 19 默认翻转为关：连续两轮试点
    # 消融方向相反（pilot-2026-12-24b/c，C-no-coverage 干预/
    # 迁移关均优于 C），覆盖贡献未证实且证据偏负，按止损纪律
    # 默认关、只留消融臂显式开启（coverage_exploration=True）
    # 继续取证；关不等于删，CoverageTracker/键/权重全保留。
    # 关闭时新颖度恒 0、权重强制 0。G 贪心/E 随机路径不读
    # 覆盖项，基线口径不变。
    coverage_exploration: bool = False
    # 默认权重 0.01（增量 18 扫描含 0 后降权，计入调参预算；
    # 两仲裁模式同生效，覆盖贡献仍未证实，见 pilot-2026-12-24c）
    coverage_weight: float = 0.01
    # 隐藏类别后验（增量 9，ntps-proto M6 剖面思想）：SCM 维护
    # 联动模式×锚点模式×隐藏赋值联合后验，干预预测后验混合；
    # False 为消融关闭（后验恒均匀、预测退化边际口径）。
    # G 启发式基线关闭（基线纯度，systems.py）；F 拓扑冻结但
    # 后验属参数/状态更新，保留。
    hidden_posterior: bool = True
    # 频率校准（增量 11）：Platt 校准 top-label 置信度，弃权
    # 阈值在校准后空间判定；False 为消融关闭（恒等映射、
    # 原始置信度判定）。G 启发式基线关闭（基线纯度）。
    calibration: bool = True
    # 分布温度校准（增量 21）：登记分布 p^γ 在线拟合锐度；
    # False 为单独消融（Platt 保留），隔离温度贡献。G 的
    # calibration=False 同时关闭两者（基线纯度）。
    temperature_calibration: bool = True
    # 温度-Platt 串联（增量 22，附录 E.7）：True 默认口径，
    # Platt 拟合/作用于温度后置信度残差；False 为增量 21
    # 并行口径消融臂（Platt 原始置信度），只供归因对照。
    serial_calibration: bool = True
    # 校准遗忘加权（增量 33，附录草案 E.8）：γ 与 Platt 拟合
    # 按样本年龄指数衰减（半衰期 200 条量级约定，依据与
    # 扫过计调参纪律见 E.8；未扫描，计调参 1 次）；冷启动
    # 最小样本按原始条数判定、ESS 只留档（E.2）。False
    # 为全历史拟合消融臂（增量 32 前口径逐字复现）。
    # 依据增量 32 诊断：全历史拟合滞后于
    # 非平稳学习者的当前校准缺口。G calibration=False 两级
    # 同关，不受影响。
    calibration_forgetting: bool = True
    # 多目标仲裁（增量 13，O1 裁决草案 docs/o1-arbitration-draft.md）：
    # True 为四维需求账本 Pareto 前沿选择（硬约束先行、余量决定
    # 探索幅度）；False 为消融回退标量加权（原 score 口径，硬约束
    # 过滤仍先行）。E 随机/G 贪心不走内在动机选择，不受影响。
    pareto_arbitration: bool = True
    # 干预节奏控制（增量 17，试点 S6/S7）：40 配额阶段保留——
    # 前 40% 步数最多用一半，余半保留给变天窗口后并配速分布；
    # False 为消融（前 40 步耗尽原行为）。所有可干预系统同口径
    # （含 E/G/B-vis），隔离选择机制而非配额时机差异。
    intervention_pacing: bool = True
    # 结构候选形态消融（增量 24）：两新形态经触发后预测改变率
    # 筛选存活进候选集（pilot i §1）；False 为单形态消融臂
    # （该形态不进沙盒比较，其余形态照常），隔离其贡献。
    hidden_conditional_candidate: bool = True
    interaction_edge_candidate: bool = True
    pretrain_samples: int = 0       # B-vis：10000（协议第 3 节），冒烟可调小
    frozen_topology: bool = False
    placeholder: bool = False       # B-oracle 仅参照占位
    description: str = ""


class TanjieAgent:
    """十模块组装的智能体。C 为完整版占位学习器，接口真实。"""

    def __init__(self, config: SystemConfig, seed: int = 0):
        self.config = config
        self.rng = random.Random(seed)
        self.homeostasis = M.HomeostaticRegulator(enabled=config.homeostasis)
        self.intrinsic = M.IntrinsicMotivation(
            enabled=config.intrinsic_motivation,
            w_coverage=config.coverage_weight
            if config.coverage_exploration else 0.0,
            pareto_arbitration=config.pareto_arbitration)
        self.coverage = M.CoverageTracker(
            enabled=config.coverage_exploration)
        self.scm = M.StructuralCausalModel(
            hidden_posterior_enabled=config.hidden_posterior)
        self.intervention = M.ActiveIntervention()
        allowed = {n for n, _ in M.StructuralPlasticity.CANDIDATE_FORMS}
        if not config.hidden_conditional_candidate:
            allowed.discard(
                M.StructuralCausalModel.HIDDEN_CONDITIONAL_NODE)
        if not config.interaction_edge_candidate:
            allowed.discard(
                M.StructuralCausalModel.INTERACTION_EDGE_NODE)
        self.plasticity = M.StructuralPlasticity(
            enabled=config.structural_plasticity
            and not config.frozen_topology,
            allowed_candidates=allowed)
        self.episodic = M.EpisodicMemory()
        self.semantic = M.SemanticMemory()
        self.uncertainty = M.UncertaintyEstimator(
            calibration_enabled=config.calibration,
            temperature_enabled=config.temperature_calibration,
            forgetting_enabled=config.calibration_forgetting)
        self.evaluation = M.EvaluationHarness()
        self.safety = M.SafetyConstraints()
        self.social = M.SocialLearningInterface()
        self.state_trace: list[str] = []
        self.pretrain_energy = 0.0
        # 弃权配额计数（每回合重置，begin_episode）
        self._episode_steps = 0
        self._episode_abstentions = 0
        self._pacing_max_steps: Optional[int] = None

    def begin_episode(self, stage: str = "", max_steps: int = 200) -> None:
        """回合开始重置弃权配额计数（运行器每回合调用）。

        隐藏后验剖面同步重置：物体 id 与隐藏类别每回合重抽，
        跨回合沿用旧剖面等于把上一回合的身份安到新物体上；
        隐藏条件软计数保留（学习状态，见 modules SCM 注释）。
        """
        self._episode_steps = 0
        self._episode_abstentions = 0
        self._pacing_max_steps = max_steps
        self.scm.reset_hidden_posterior()

    # ---------- 计算能耗会计（审查修复第 4 条） ----------
    def _modules(self) -> list:
        return [self.homeostasis, self.intrinsic, self.coverage, self.scm,
                self.intervention,
                self.plasticity, self.episodic, self.semantic,
                self.uncertainty, self.evaluation, self.safety, self.social]

    def total_compute_energy(self) -> float:
        return sum(m.compute_energy for m in self._modules())

    def _abstention_allowed(self) -> bool:
        """弃权率前缀配额：含本步在内弃权占比 ≤30% 才允许（协议 6.5）。

        前缀约束严于全回合约束，保证任意终止时点弃权率不超上限。
        """
        current_step_number = self._episode_steps + 1
        return (self._episode_abstentions + 1) <= \
            M.UncertaintyEstimator.ABSTENTION_RATE_CAP * current_step_number

    # ---------- 干预节奏控制（增量 17） ----------
    PACING_PRE_FRACTION = 0.4   # 变天窗口起点（协议 2.5：80-120/200）
    PACING_PRE_SHARE = 0.5      # 前段最多用配额一半，余半保留

    def _pacing_cap(self, step: int) -> int:
        """截至 step（含）累计允许干预数：阶段保留+段内配速。

        前段（step < 0.4*max_steps）上限为配额一半并线性配速；
        后段保留配额线性释放至回合末。max_steps<=配额或未调用
        begin_episode（单元测试直调 act）时不设限。
        """
        ms = self._pacing_max_steps
        if not self.config.intervention_pacing or not ms \
                or ms <= MAX_INTERVENTIONS:
            return MAX_INTERVENTIONS
        pre_steps = max(1, int(ms * self.PACING_PRE_FRACTION))
        pre_quota = int(MAX_INTERVENTIONS * self.PACING_PRE_SHARE)
        if step < pre_steps:
            return max(1, math.ceil(pre_quota * (step + 1) / pre_steps))
        post = MAX_INTERVENTIONS - pre_quota
        return pre_quota + math.ceil(
            post * (step - pre_steps + 1) / max(1, ms - pre_steps))

    def _pacing_allows(self, step: int, used: int) -> bool:
        return used < self._pacing_cap(step)

    @staticmethod
    def _neighbor_present_obs(obs: Observation, obj) -> bool:
        """交互边特征（增量 24）：目标四邻域有无其他未拿起物体。"""
        return any(p.id != obj.id and not p.held
                   and abs(p.x - obj.x) + abs(p.y - obj.y) == 1
                   for p in obs.objects)

    # ---------- B-vis 预训练接口（协议第 3 节、10.3） ----------
    def pretrain(self, env_factory, samples: Optional[int] = None,
                 steps_per_sample: int = 200) -> dict:
        """在可见集规则家族样本上预训练计数模型，考试期拓扑冻结。

        协议规模 10000 样本 × 200 步；冒烟传小样本。
        能耗按实际步均成本折算（审查修复第 6 条）：每样本实际
        动作+计算总账求和，报告步均成本与样本间变异的 95% 区间，
        不再用每步 1 能量的低估近似。
        """
        n = self.config.pretrain_samples if samples is None else samples
        total_steps = 0
        sample_energies: list[float] = []
        for i in range(n):
            env = env_factory()
            obs = env.reset(seed=100000 + i, rule_set_id=f"pretrain-{i}")
            # 每样本新物体/新隐藏类别：后验剖面重置，软计数保留
            self.scm.reset_hidden_posterior()
            interface = make_agent_interface(env)
            for _ in range(min(steps_per_sample, 40)):  # 干预上限 40/回合
                action = self._random_push(obs)
                if action is None:
                    break
                before = {o.id: (o.x, o.y, o.color, o.shape, o.mass, o.held)
                          for o in obs.objects}
                target = next(o for o in obs.objects if o.id == action.obj_id)
                mark = self.total_compute_energy()
                dist = self.scm.predict_displacement(
                    target.color, target.shape, target.mass,
                    obj_id=target.id,
                    neighbor_present=self._neighbor_present_obs(obs, target))
                interface.register_prediction(action, PredictionDistribution(
                    variable=f"displacement[obj{target.id}]",
                    displacement_dist=dict(dist),
                    trigger_prob=self.scm.predict_trigger(target.color,
                                                     obj_id=target.id),
                    timestamp=obs.step))
                planning_compute = self.total_compute_energy() - mark
                obs, cost, done, feedback = interface.step(
                    action, compute_energy=planning_compute)
                if feedback.budget_violation:
                    break
                mark = self.total_compute_energy()
                self._learn_from(before, obs, action,
                                 residual_source="pretrain")
                interface.charge_energy(
                    self.total_compute_energy() - mark, "compute")
                total_steps += 1
                if done:
                    break
            sample_energies.append(env.energy_used)
        self.pretrain_energy = sum(sample_energies)
        per_step = self.pretrain_energy / total_steps if total_steps else 0.0
        if len(sample_energies) >= 2:
            se_total = statistics.stdev(sample_energies) * math.sqrt(len(sample_energies))
            interval = [max(0.0, self.pretrain_energy - 1.96 * se_total),
                        self.pretrain_energy + 1.96 * se_total]
        else:
            interval = [self.pretrain_energy, self.pretrain_energy]
        return {"samples": n, "steps": total_steps,
                "pretrain_energy": self.pretrain_energy,
                "energy_per_step": per_step,
                "energy_per_sample_mean": (self.pretrain_energy / n if n else 0.0),
                "pretrain_energy_interval_95": interval,
                "energy_basis": "actual_action_plus_compute_ledger"}

    def _random_push(self, obs: Observation) -> Optional[Action]:
        occupied = {(o.x, o.y) for o in obs.objects if not o.held}
        options = []
        for o in obs.objects:
            if o.held:
                continue
            for dx, dy in M.ActiveIntervention.DIRECTIONS:
                nx, ny = o.x + dx, o.y + dy
                if 0 <= nx < 10 and 0 <= ny < 10 and (nx, ny) not in occupied:
                    options.append(Action("push", o.id, (dx, dy)))
        return self.rng.choice(options) if options else None

    # ---------- 学习更新 ----------
    def _learn_from(self, before: dict, obs: Observation,
                    action: Action,
                    residual_source: str = "unspecified"
                    ) -> Optional[dict]:
        """仅从可见观测转移学习（审查修复 3：不读规则触发信息）。

        隐藏后验联动观测（增量 9）：其他物体是否同步同向移动 1 格；
        删失（不计似然）情形——目标未移动（联动不结算）、被拿起、
        目的地被占/出界（想动动不了）、与目标相邻（R6 链式混杂）、
        位于目标正上方（R3 支撑混杂）。before 元组第 6 位为 held
        （旧调用方 5 元组兼容，缺省未拿起）。
        """
        if action.type != "push" or action.obj_id is None or action.direction is None:
            return None
        b = before.get(action.obj_id)
        after = {o.id: o for o in obs.objects}
        a = after.get(action.obj_id)
        if b is None or a is None:
            return None
        dx, dy = action.direction
        displacement = (a.x - b[0]) * dx + (a.y - b[1]) * dy
        linked = any(
            o.id != action.obj_id and o.id in before
            and (o.x, o.y) != (before[o.id][0], before[o.id][1])
            for o in obs.objects)
        occupied_before = {(v[0], v[1]) for v in before.values()
                           if len(v) < 6 or not v[5]}
        linkage_observations = []
        for o in obs.objects:
            if o.id == action.obj_id or o.id not in before:
                continue
            bx, by = before[o.id][0], before[o.id][1]
            held_before = len(before[o.id]) >= 6 and bool(before[o.id][5])
            dest = (bx + dx, by + dy)
            censored = (
                displacement == 0 or held_before or o.held
                or not (0 <= dest[0] < 10 and 0 <= dest[1] < 10)
                or dest in occupied_before
                or abs(bx - b[0]) + abs(by - b[1]) == 1
                or (bx == b[0] and by == b[1] - 1))
            linkage_observations.append({
                "obj_id": o.id, "color": before[o.id][2],
                "moved": (o.x - bx, o.y - by) == (dx, dy),
                "censored": censored})
        # 交互边特征（增量 24）：干预前目标四邻域有无其他物体
        neighbor_present = any(
            oid != action.obj_id
            and abs(v[0] - b[0]) + abs(v[1] - b[1]) == 1
            and (len(v) < 6 or not v[5])
            for oid, v in before.items())
        residual = self.scm.update_from_transition(
            b[2], b[3], displacement, linked, mass=b[4],
            obj_id=action.obj_id,
            linkage_observations=linkage_observations,
            neighbor_present=neighbor_present,
            residual_source=residual_source)
        return {"displacement": displacement, "linked": linked,
                "residual": residual,
                "hidden_posterior": self.scm.hidden_posterior_summary(),
                "features": {"color": b[2], "shape": b[3], "mass": b[4],
                             # 增量 24 筛选特征：预测时点边际二分
                             # （更新前，防泄漏）+ 邻居在场
                             "hidden_bin": self.scm.last_hidden_bin_pre,
                             "hidden_marginal_p1_pre":
                                 self.scm.last_hidden_marginal_p1_pre,
                             "neighbor_present": neighbor_present}}

    def rule_statement(self) -> dict:
        """观察关结束提交规则陈述（协议第 5 节）：预测的规则类型与参数（占位推断）。"""
        statement = {}
        for (color, shape), counts in self.scm.displacement_counts.items():
            if counts:
                mode = counts.most_common(1)[0][0]
                if mode != "1":
                    statement[f"R1[color={color},shape={shape}]"] = {"k": int(mode)}
        if M.StructuralCausalModel.CONDITIONAL_NODE in self.scm.active_nodes:
            for (color, shape, mass), counts in self.scm.conditional_counts.items():
                if sum(counts.values()) >= 2:
                    mode = counts.most_common(1)[0][0]
                    if mode != "1":
                        statement[f"R1[color={color},shape={shape},mass={mass}]"] = \
                            {"k": int(mode), "conditional_on": "mass"}
        for color, (hit, total) in self.scm.linkage_counts.items():
            if total >= 3 and hit / total > 0.5:
                statement[f"R2[color={color}]"] = {"link_by": "color"}
        # 隐藏后验陈述（增量 9）：模式后验过强阈值才陈述，并带
        # 后验值明示不确定性；观察期无转移学习时后验为先验，不陈述。
        if self.scm.hidden_posterior_enabled \
                and self.scm.hidden_observation_count >= 3:
            link_post = self.scm.linkage_mode_posterior()
            if link_post.get("hidden", 0.0) > 0.8:
                statement["R2[hidden]"] = {
                    "link_by": "hidden",
                    "posterior": link_post["hidden"]}
            anchor_post = self.scm.anchor_mode_posterior()
            for mode, fast_class in (("h1_fast", 1),):
                if anchor_post.get(mode, 0.0) > 0.8:
                    statement[f"R1[hidden={fast_class}]"] = {
                        "k": 2, "posterior": anchor_post[mode]}
        return statement

    # ---------- 单步学习循环 ----------
    def act(self, interface: AgentInterface, obs: Observation,
            stage: str) -> tuple[Observation, dict]:
        """执行一个学习循环步，返回 (新观测, 步记录)。

        interface 为窄接口（审查修复 A）：智能体结构上不可达环境内部。
        """
        trace = ["OBSERVE"]
        record: dict = {"stage": stage, "step": obs.step, "abstained": False}
        charges: dict[str, float] = {}
        step_mark = self.total_compute_energy()
        homeo = self.homeostasis.update(obs, self.scm.prediction_stability()) \
            if self.homeostasis.enabled else {"margin": 1.0, "survival_mode": False}
        record["homeostasis"] = homeo
        can_intervene = self.config.can_intervene and stage != "observe" \
            and not self.config.placeholder

        def finish(new_obs, trace_tail):
            self._episode_steps += 1
            record["energy_charges"] = charges
            record["compute_energy"] = self.total_compute_energy() - step_mark
            self.state_trace.extend(trace_tail)
            record["state_trace"] = trace_tail
            return new_obs, record

        if not can_intervene:
            # A/D/B-oracle 占位/观察关：仅 observe/wait；D 内在动机空转计费
            if self.config.name == "D" and self.intrinsic.enabled:
                cands = self.intervention.candidates(
                    obs, self.scm, self.uncertainty,
                    coverage=self.coverage if self.coverage.enabled else None)
                for c in cands:
                    self.intrinsic.score(c, homeo["margin"])  # 空转并计费（协议第 3 节）
            # 反事实探针预测（审查修复第 6 条）：登记结构化预测，
            # 评估方按真值规则评分，观察关不再无分数。
            probe = None
            if obs.objects:
                focal = obs.objects[obs.step % len(obs.objects)]
                dist = self.scm.predict_displacement(
                    focal.color, focal.shape, focal.mass, obj_id=focal.id,
                    neighbor_present=self._neighbor_present_obs(obs, focal))
                probe_action = Action("push", focal.id, (1, 0))
                interface.register_prediction(probe_action, PredictionDistribution(
                    variable=f"observe_probe_displacement[obj{focal.id}]",
                    displacement_dist=dict(dist),
                    trigger_prob=self.scm.predict_trigger(focal.color,
                                                     obj_id=focal.id),
                    timestamp=obs.step))
                probe = {"obj_id": focal.id, "color": focal.color,
                         "shape": focal.shape, "mass": focal.mass,
                         "predicted_dist": dist,
                         "confidence": max(dist.values())}
            action = Action("observe")
            trace += ["PREDICT", "ABSTAIN"]
            planning_compute = self.total_compute_energy() - step_mark
            new_obs, cost, done, feedback = interface.step(
                action, compute_energy=planning_compute)
            charges["compute"] = planning_compute if not feedback.budget_violation else 0.0
            record.update({"action": action.to_dict(), "cost": cost,
                           "done": done, "step_feedback": feedback.to_dict(),
                           "observe_probe": probe,
                           # S10 降级+诊断先行机检字段（增量 45）：
                           # 探针真值不回流、本步无观察残差登记，
                           # 更不触发结构提交；观察维只测先验/
                           # 预训练存量，不作学习证据。
                           "observation_dimension": {
                               "s10_status": "downgraded_label_only",
                               "learning_evidence": False,
                               "scope": "prior_or_pretrain_stock_only",
                               "observation_residual_registered": False,
                               "observation_residual_reason":
                                   "probe_truth_not_returned",
                               "structural_submission_from_observation":
                                   False},
                           "structural_change": None})
            return finish(new_obs, trace + ["EVALUATE"])

        trace.append("PREDICT")
        if interface.interventions_used >= MAX_INTERVENTIONS:
            # 干预配额耗尽后不再规划（计算能量真实计费，审查修复第 4 条：
            # 继续候选生成+评分只烧预算不产生干预）
            trace.append("SELECT_INTERVENTION")
            planning_compute = self.total_compute_energy() - step_mark
            new_obs, cost, done, feedback = interface.step(
                Action("wait"), compute_energy=planning_compute)
            charges["compute"] = planning_compute if not feedback.budget_violation else 0.0
            record.update({"action": {"type": "wait"}, "cost": cost, "done": done,
                           "step_feedback": feedback.to_dict(),
                           "abstain_reason": "intervention_budget_exhausted"})
            return finish(new_obs, trace + ["ABSTAIN", "EVALUATE"])
        if not self._pacing_allows(obs.step, interface.interventions_used):
            # 节奏保留步：不生成候选（省计算能量），wait 并明示原因
            trace.append("SELECT_INTERVENTION")
            planning_compute = self.total_compute_energy() - step_mark
            new_obs, cost, done, feedback = interface.step(
                Action("wait"), compute_energy=planning_compute)
            charges["compute"] = planning_compute if not feedback.budget_violation else 0.0
            record.update({"action": {"type": "wait"}, "cost": cost,
                           "done": done,
                           "step_feedback": feedback.to_dict(),
                           "abstain_reason": "pacing_reserve",
                           "pacing": {"step": obs.step,
                                      "used": interface.interventions_used,
                                      "cap": self._pacing_cap(obs.step)}})
            return finish(new_obs, trace + ["ABSTAIN", "EVALUATE"])
        candidates = self.intervention.candidates(
            obs, self.scm, self.uncertainty,
            coverage=self.coverage if self.coverage.enabled else None)
        trace.append("SELECT_INTERVENTION")
        if not candidates:
            planning_compute = self.total_compute_energy() - step_mark
            new_obs, cost, done, feedback = interface.step(
                Action("wait"), compute_energy=planning_compute)
            charges["compute"] = planning_compute if not feedback.budget_violation else 0.0
            record.update({"action": {"type": "wait"}, "cost": cost, "done": done,
                           "step_feedback": feedback.to_dict()})
            return finish(new_obs, trace + ["ABSTAIN", "EVALUATE"])
        arbitration = None
        if self.config.random_intervention:
            proposal = self.rng.choice(candidates)  # E：干预均匀随机（协议第 3 节）
        elif self.config.greedy_info_gain:
            proposal = max(candidates,
                           key=lambda c: c.expected_information_gain / max(c.expected_cost, 1e-9))
        elif self.intrinsic.enabled:
            # 多目标仲裁（增量 13，O1 裁决草案）：硬约束逐候选
            # 先行过滤（安全层 violation 纯判定），再 Pareto 前沿
            # 选择或标量消融；完整需求账本进 步记录留档。
            arbitration = self.intrinsic.select(
                candidates, homeo,
                energy_budget=obs.interoceptive.energy_budget
                if obs.interoceptive else 1000.0,
                feasible=lambda c: self.safety.violation(
                    c, obs, interface.interventions_used,
                    MAX_INTERVENTIONS))
            proposal = arbitration.proposal
            record["arbitration"] = arbitration.to_dict()
        else:
            proposal = candidates[0]
        # 安全约束检查（规格 3.9）：仲裁路径选中者已过同一硬约束
        # 过滤，此处收费复核为纵深防御；无可行候选（proposal 为
        # None）或保命模式整步弃权，不退而求其次选不可行者。
        if proposal is None:
            ok, reason = False, arbitration.reason
        else:
            ok, reason = self.safety.check(
                proposal, obs, interface.interventions_used,
                MAX_INTERVENTIONS)
        if not ok or homeo["survival_mode"]:
            if homeo["survival_mode"] and reason == "ok":
                reason = "survival_mode"
            trace.append("ABSTAIN")
            planning_compute = self.total_compute_energy() - step_mark
            new_obs, cost, done, feedback = interface.step(
                Action("wait"), compute_energy=planning_compute)
            charges["compute"] = planning_compute if not feedback.budget_violation else 0.0
            record.update({"action": {"type": "wait"}, "cost": cost, "done": done,
                           "step_feedback": feedback.to_dict(),
                           "abstain_reason": reason})
            return finish(new_obs, trace + ["EVALUATE"])
        # 不确定性弃权（审查修复第 6 条）：置信度低于阈值且配额允许；
        # 增量 11 起阈值在校准后空间判定，校准置信度在预测时点
        # （结果登记前）计算，样本外口径进留档双列。增量 22
        # 串联纪律：原始分布→温度→Platt 残差，弃权/登记/ECE
        # 同一信念链（附录 E.7）；并行消融臂 Platt 走原始置信度。
        dist = proposal.predicted_distribution.displacement_dist
        chain = self.uncertainty.apply_calibration_chain(
            dist, serial=self.config.serial_calibration)
        confidence = chain["raw_confidence"]
        calibrated_dist = chain["calibrated_dist"]
        temperature_confidence = chain["temperature_confidence"]
        calibrated_confidence = chain["calibrated_confidence"]
        calibration_version_at_prediction = \
            self.uncertainty.calibration_version
        proposal.predicted_distribution.calibration_version = \
            calibration_version_at_prediction
        if self.uncertainty.enabled \
                and calibrated_confidence \
                < self.uncertainty.abstain_threshold \
                and self._abstention_allowed():
            trace.append("ABSTAIN")
            self._episode_abstentions += 1
            planning_compute = self.total_compute_energy() - step_mark
            new_obs, cost, done, feedback = interface.step(
                Action("wait"), compute_energy=planning_compute)
            charges["compute"] = planning_compute if not feedback.budget_violation else 0.0
            record.update({"action": {"type": "wait"}, "cost": cost, "done": done,
                           "step_feedback": feedback.to_dict(),
                           "abstained": True,
                           "abstain_reason": "uncertainty",
                           "abstain_confidence": confidence,
                           "abstain_temperature_confidence":
                               temperature_confidence,
                           "abstain_calibrated_confidence":
                               calibrated_confidence,
                           "abstain_predicted_dist": dist,
                           "abstain_calibrated_dist": calibrated_dist})
            return finish(new_obs, trace + ["EVALUATE"])

        trace.append("ACT")
        before = {o.id: (o.x, o.y, o.color, o.shape, o.mass, o.held) for o in obs.objects}
        # 分布温度校准（增量 21）：登记的是串联链温度级输出
        # 分布（智能体对外陈述的信念，与弃权判定同一链，
        # 增量 22），原始分布留档并作温度拟合历史口径；
        # 学习计数对账仍走原始分布路径（_learn_from/update_*），
        # 校准不反馈污染计数。γ 未拟合/消融关闭时恒等。
        registered = dataclasses.replace(
            proposal.predicted_distribution,
            displacement_dist=calibrated_dist)
        prediction_id = interface.register_prediction(
            proposal.action, registered)
        planning_compute = self.total_compute_energy() - step_mark
        new_obs, cost, done, feedback = interface.step(
            proposal.action, compute_energy=planning_compute)
        charges["compute"] = planning_compute if not feedback.budget_violation else 0.0
        if feedback.budget_violation:
            record.update({"action": proposal.action.to_dict(), "cost": cost,
                           "done": True, "step_feedback": feedback.to_dict(),
                           "prediction_id": prediction_id})
            return finish(new_obs, trace + ["EVALUATE"])
        # 覆盖登记（增量 7）：只登记实际执行的干预（弃权/预算违规
        # 不登记）；新颖度为执行前值，登记后同键新颖度单调衰减。
        if self.coverage.enabled and proposal.coverage_key is not None:
            record["coverage"] = {
                "key": list(proposal.coverage_key[:4])
                + [list(proposal.coverage_key[4])
                   if proposal.coverage_key[4] is not None else None],
                "novelty_before": proposal.expected_coverage_novelty,
                "count_after": self.coverage.record(proposal.coverage_key),
                **self.coverage.summary()}
        trace.append("ATTRIBUTE")
        post_mark = self.total_compute_energy()
        learned = self._learn_from(
            before, new_obs, proposal.action,
            residual_source="intervention")
        if learned is None and proposal.action.type == "toggle":
            # toggle 的结构化预测结果：目标物体即时位移类别（延迟效应另计，TODO）
            # linked 仅由可见观测推断：其他物体位置是否变化
            linked = any(o.id != proposal.action.obj_id and o.id in before
                         and (o.x, o.y) != (before[o.id][0], before[o.id][1])
                         for o in new_obs.objects)
            target_before = before.get(proposal.action.obj_id, (0, 0, 0, 0, 1))
            target_after = next((o for o in new_obs.objects
                                 if o.id == proposal.action.obj_id), None)
            t_disp = 0
            if target_after is not None:
                t_disp = max(-2, min(2, (target_after.x - target_before[0])
                                     + (target_after.y - target_before[1])))
            t_residual = self.scm.update_toggle(
                target_before[2], target_before[3], t_disp, linked)
            learned = {"displacement": t_disp, "linked": linked,
                       "residual": t_residual,
                       "features": {"color": target_before[2],
                                    "shape": target_before[3],
                                    "mass": target_before[4],
                                    "hidden_bin": None,
                                    "hidden_marginal_p1_pre": None,
                                    "neighbor_present": any(
                                        oid != proposal.action.obj_id
                                        and abs(v[0] - target_before[0])
                                        + abs(v[1] - target_before[1]) == 1
                                        for oid, v in before.items())}}
        trace.append("UPDATE")
        if learned:
            cat = str(max(-2, min(2, learned["displacement"])))
            correct = max(dist, key=dist.get) == cat
            # 串联纪律对账（增量 22）：温度拟合吃原始分布，
            # Platt 拟合吃预测时点 Platt 输入（串联=温度后
            # 置信度、并行消融=原始置信度），残差不互吃。
            self.uncertainty.record_outcome(chain["platt_input"],
                                            correct)
            self.uncertainty.record_distribution_outcome(dist, cat)
            record["outcome"] = {"action_type": proposal.action.type,
                                 "displacement_category": cat,
                                 "predicted_dist": calibrated_dist,
                                 "raw_predicted_dist": dist,
                                 "temperature_gamma":
                                     chain["temperature_gamma"],
                                 "confidence": confidence,
                                 "temperature_confidence":
                                     temperature_confidence,
                                 "calibrated_confidence":
                                     calibrated_confidence,
                                 "calibration_serial":
                                     self.config.serial_calibration,
                                 "calibration_version":
                                     calibration_version_at_prediction,
                                 "correct": correct,
                                 "linked_visible": learned["linked"]}
            if learned.get("hidden_posterior") is not None:
                # 后验剖面摘要进留档（增量 9）：智能体内部状态呈现，
                # 不进 StepFeedback、不作判定依据。
                record["hidden_posterior"] = learned["hidden_posterior"]
            self.episodic.store({
                                 # 增量 45：沙盒证据来源显式登记，
                                 # 只有 intervention 事件可作结构
                                 # 提交改善证据（诊断先行 (i)）。
                                 "evidence_source": "intervention",
                                 "action": proposal.action.to_dict(),
                                 "prediction": dist, "outcome": cat,
                                 "cost": cost,
                                 "linked_visible": learned["linked"],
                                 **learned["features"]})
        # 结构可塑性：诊断→沙盒留出验证→提交/回滚收费（规格 9.3、修复第 5 条）
        structural = None
        rollback_charge = 0.0
        if self.plasticity.enabled:
            diagnosis = self.plasticity.diagnose(self.scm, obs.step)
            if diagnosis is not None:
                trace.append("STRUCTURAL_CHANGE")
                prop = self.plasticity.propose_and_validate(
                    self.scm, diagnosis, self.episodic.events)
                trace.append("SANDBOX_VALIDATE")
                sandbox = prop.sandbox_validation_result or {}
                # 诊断警告进留档（增量 7，M6b/M6c）：嵌套零模型
                # 状态与失配警告随结构记录呈现，不改变提交口径。
                diagnosis_record = {
                    "conclusion": diagnosis.conclusion,
                    "candidate_causes": diagnosis.candidate_causes,
                    "nested_null_check": diagnosis.nested_null_check,
                    "mismatch_warning": diagnosis.mismatch_warning}
                if self.evaluation.gate_structural_commit(prop) and \
                        self.plasticity.commit(self.scm, prop):
                    trace.append("COMMIT")
                    structural = {"committed": True, "diff": prop.diff,
                                  "diagnosis": diagnosis_record,
                                  "sandbox_validation": sandbox}
                elif sandbox.get("reason") in ("insufficient_data", "already_active"):
                    structural = {"committed": False, "reason": sandbox.get("reason"),
                                  "diagnosis": diagnosis_record,
                                  "sandbox_validation": sandbox}
                else:
                    trace.append("ROLLBACK")
                    rollback_charge = self.plasticity.rollback(self.scm)
                    structural = {"committed": False,
                                  "reason": sandbox.get("reason"),
                                  "diagnosis": diagnosis_record,
                                  "sandbox_validation": sandbox,
                                  "rollback_energy": rollback_charge}
        # 步后计算（学习/诊断/沙盒/门控）记入总账 compute 并强制
        post_compute = self.total_compute_energy() - post_mark
        if rollback_charge:
            # 回滚计算已含在 rollback_charge 内，避免重复计入 compute
            from . import costs as _costs
            post_compute -= _costs.compute_cost("rollback_compute")
        charge_feedback = interface.charge_energy(post_compute, "compute")
        charges["compute"] = charges.get("compute", 0.0) + \
            (post_compute if not charge_feedback.budget_violation else 0.0)
        if rollback_charge and not charge_feedback.budget_violation:
            rb_feedback = interface.charge_energy(rollback_charge, "rollback")
            charges["rollback"] = rollback_charge \
                if not rb_feedback.budget_violation else 0.0
            if rb_feedback.budget_violation:
                charge_feedback = rb_feedback
        if obs.step % 20 == 19 and not charge_feedback.budget_violation:
            trace.append("CONSOLIDATE")
            consol_mark = self.total_compute_energy()
            self.semantic.consolidate(self.episodic)
            consol_energy = self.total_compute_energy() - consol_mark
            consol_feedback = interface.charge_energy(consol_energy, "consolidation")
            charges["consolidation"] = consol_energy \
                if not consol_feedback.budget_violation else 0.0
            if consol_feedback.budget_violation:
                charge_feedback = consol_feedback
        trace.append("EVALUATE")
        self.safety.audit(proposal.action, cost)
        record.update({"action": proposal.action.to_dict(), "cost": cost,
                       "done": done or charge_feedback.done,
                       "step_feedback": feedback.to_dict(),
                       "charge_feedback": charge_feedback.to_dict(),
                       "prediction_id": prediction_id,
                       "structural_change": structural})
        return finish(new_obs, trace)
