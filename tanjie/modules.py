"""十模块接口与骨架（技术规格 v2 第 3 节）。

初稿定位：接口真实、状态真实、学习器为简单可运行占位并明确标注 TODO。
开放问题 O2（残差归因可辨识性）、O3（干预一致性）在对应模块中以
TODO 标注位置，不偷偷做决定（规格 9.7）。O1（多目标仲裁）增量 13
给出裁决草案并落地（IntrinsicMotivation 的 Pareto 前沿选择，
docs/o1-arbitration-draft.md）；草案待冻结，未冻结前其中的数值
约定不得宣称为已冻结协议参数。
"""
from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Callable, Optional

from . import costs
from .types import (
    Action, AttributionDiagnosis, BorrowedModel, InterventionProposal,
    Observation, PredictionDistribution, StructuralChangeProposal,
)

DISPLACEMENT_CATEGORIES = ["-2", "-1", "0", "1", "2"]


class Module:
    name = "module"

    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        # 累计计算能耗（协议能量单位，按 costs.py 约定常数表折算，
        # 非物理测量；智能体按步差额经窄接口计入环境总账并强制）
        self.compute_energy = 0.0

    def _charge(self, operation: str, units: float = 1.0) -> float:
        amount = costs.compute_cost(operation, units)
        self.compute_energy += amount
        return amount


class HomeostaticRegulator(Module):
    """稳态调节器（规格 3.1）：h_t、设定点 h*、红线 h_min、探索余量 B_t。

    TODO: 设定点来源需新设计（先验给定 vs 发育形成，规格 3.1 未解）。
    初稿设定点先验给定：能量余量比例目标 0.5，红线 0.05。
    """

    name = "homeostatic_regulator"

    def __init__(self, enabled: bool = True):
        super().__init__(enabled)
        self.h_star = {"energy_ratio": 0.5, "prediction_stability": 0.8}
        self.h_min = {"energy_ratio": 0.05}
        self.h = {"energy_ratio": 1.0, "prediction_stability": 0.5}

    def update(self, obs: Observation, prediction_stability: float) -> dict:
        budget = obs.interoceptive.energy_budget if obs.interoceptive else 1000.0
        self.h["energy_ratio"] = obs.energy_remaining / budget if budget else 0.0
        self.h["prediction_stability"] = prediction_stability
        imbalance = math.sqrt(sum((self.h[k] - self.h_star[k]) ** 2 for k in self.h_star))
        survival = self.h["energy_ratio"] < self.h_min["energy_ratio"]
        # 余量 B_t = f(h - h_min)，单调递增（规格 3.1）；初稿线性形式
        margin = max(0.0, self.h["energy_ratio"] - self.h_min["energy_ratio"])
        self._charge("homeostasis_update")
        # h_star/h_min 随状态一并给出（增量 13）：多目标仲裁的
        # 稳态收益维需要设定点算预期失衡变化，不在仲裁侧另抄一份
        # 常数（两处漂移）。均为副本，调用方改写不回污染调节器。
        return {"h": dict(self.h), "h_star": dict(self.h_star),
                "h_min": dict(self.h_min), "imbalance": imbalance,
                "survival_mode": survival, "margin": margin}


class StructuralCausalModel(Module):
    """结构因果模型 SCM（规格 3.3）——计数型学习器 + 隐藏类别后验。

    真实部分：变量/边集合、来源标注、干预预测接口 P(y|do(x)) 形式、
    残差计算、隐藏类别联合后验（增量 9，见下）。占位部分：结构方程
    用经验计数分布代替，未做一般因果发现。
    O3（增量 38）：干预一致性三子测试已定义
    （tanjie/intervention_consistency.py，docs/o3-intervention-consistency.md）；
    审计确认本类条件变量 color/shape/hidden 后验分格无 do 接口、
    结构性不通过——此处预测是条件预测 P(y|属性,动作)，不是
    P(y|do(属性))；mass 增量 43 获得 adjust_mass 真 do 接口并
    送测通过三子测试，但预测路径未改写为 do 演算。门控已接
    留档（增量 39–40），O3 未关闭。

    隐藏类别后验（增量 9，灵感来源 ntps-proto M6 隐藏源剖面推断，
    见 docs/inspiration-ntps.md）：对每物体维护隐藏类别（基数 2，
    协议 1.1）后验。剖面思想对应物：不估点值，而在假设空间上维护
    完整后验剖面——联动模式 {none,color,hidden} × 位移锚点模式
    {none,h1_fast} × 全物体隐藏赋值（n≤8 时 2^n 可枚举，
    6×256=1536 假设），均匀先验，由可见转移观测贝叶斯更新：
    联动观测（push 后其他物体是否同步同向移动 1 格；被阻挡/相邻
    链式混杂者由智能体侧删失不计）与锚点观测（目标位移格数；
    h_fast 类预期 2 格、其余 1 格）。似然带混杂地板
    HIDDEN_EPSILON（R3/R4/R5/R6 等其他规则、观测噪声造成的
    表观联动/位移不使假设概率归零）。纪律：
    - 只用智能体可见转移，不读规则触发/隐藏真值（审查修复 3）；
    - 标签对称性：仅联动证据只能定相对划分（同类/异类），
      边际保持 0.5 不虚假集中；绝对标签由锚点定义——h=1 即
      锚点阳性类（位移 2 格类）。环境规则若以 hidden=0 为特殊
      类，推断标签与环境真值互换，但划分与预测混合不变；
      规则陈述中的 hidden 值只在锚点约定下成立；
    - 无信号（全删失/无观测）后验恒为先验；
    - 后验是假设族内的剖面，不是规律证据：假设族外规则
      （如谓词引用 hidden 的 R4/R5/R7）会使后验失配，
      正式采信前仍须嵌套零模型检验与失配校准（M6b/M6c、O2）；
    - 物体身份只在回合内有效（id 每回合重抽隐藏类别），
      begin_episode 重置后验剖面；隐藏条件计数跨回合保留
      （与位移计数同为学习状态）。
    干预预测用后验混合：位移分布按隐藏条件软计数
    (color,shape,mass,h) 以边际后验加权，触发概率同理按
    (color,h) 软计数混合；软计数不足时回退边际计数预测。
    消融：hidden_posterior_enabled=False 时后验恒均匀、
    预测退化为原边际/条件计数口径（SystemConfig.hidden_posterior）。
    枚举记账（增量 10）：登记扩增、似然更新扫描、权重归一化
    扫描（边际/同类/模式/摘要）均按实际假设数以
    costs.hidden_posterior_per_hypothesis 计入计算能耗总账并
    参与预算强制；消融关闭时不枚举、不收费。常数为代码层
    约定，正式实验前须协议修订整表冻结（见 costs.py docstring
    与 docs/protocol-v1.4-appendix-draft.md）。
    """

    name = "structural_causal_model"

    # 结构可塑性可新增的条件节点（审查修复第 5 条）：节点激活后真正
    # 进入预测路径——位移分布改按 (color, shape, mass) 条件计数，
    # 基线（F 消融/未提交）只按 (color, shape) 边际计数，无法表达
    # 质量条件依赖。仍是计数型占位学习器，不夸大为因果发现。
    CONDITIONAL_NODE = "displacement_by_mass"
    CONDITIONAL_MIN_COUNT = 2  # 条件计数达到此数才接管预测，否则回退边际
    # 池化回退节点（增量 18）：试点证据显示 mass 从不进 R1 谓词
    # 定义域（any/color/shape/hidden），mass 条件候选结构性无
    # 改善、沙盒正确拒绝；真正稀疏的是 (color,shape) 12 格。
    # 池化节点激活后，格计数先验均值改由同色异形+同形异色
    # 邻居计数经验估计（层级回退），先验总伪计数不变。
    POOLED_NODE = "displacement_pooled_backoff"
    # 结构候选形态筛选（增量 24）：两种新形态先影子计数 + 沙盒
    # 测触发后预测改变率，零改变者淘汰不进候选集/消融；存活者
    # 才进 propose_and_validate 候选集与预测路径（见 pilot i）。
    # (1) 隐藏类别后验条件节点：按预测时点（结果更新前）后验
    # 边际 P(h=1) 二分分格，与既有软计数混合不同——硬分格计数
    # 替换格计数；边际恒 0.5 时分格退化为单格、预测不改变，
    # 正是筛选要测的零改变形态。分格用更新前边际防结果泄漏
    # （更新后边际含本次结果，条件于它等于偷看答案）。
    HIDDEN_CONDITIONAL_NODE = "displacement_by_hidden_posterior"
    # (2) 物体间交互边节点：按目标四邻域有无其他物体分格
    # （邻接是 R6 链式/R3 支撑的共同关系形态；候选生成已排除
    # 头顶有物与目的地被占，剩余邻接变异来自侧/下方邻居）。
    # 增量 25 非对称接管：只有 neighbor_present=True 分支是
    # 交互假设，无邻居是基线情形、回退边际/软混合——试点 j
    # 同轨迹反事实显示对称分格伤害 96% 来自无邻居分支（分格
    # 碎片化+跳过软混合，纯付代价无信号）。影子计数两分支
    # 照常收集（沙盒/诊断用），接管只用 True 分支。
    INTERACTION_EDGE_NODE = "displacement_by_interaction_edge"
    PRIOR_TOTAL = 5.5  # dist_from_counts 默认先验伪计数总量
    # 隐藏类别后验（增量 9）：基数与协议 1.1 一致；epsilon 为混杂
    # 似然地板（代码层约定，未经失配校准，正式实验前须冻结或降级）
    HIDDEN_CARDINALITY = 2
    HIDDEN_EPSILON = 0.10
    HIDDEN_MAX_OBJECTS = 12  # 联合赋值枚举上限 2^12×9 假设
    HIDDEN_MIN_SOFT_COUNT = 2.0  # 隐藏条件软计数达到此量才进预测混合
    LINKAGE_MODES = ("none", "color", "hidden")
    RESIDUAL_SOURCES = ("intervention", "observation", "pretrain",
                        "unspecified")
    # 诊断先行唯一可触发/可作提交证据的残差来源（增量 45）
    STRUCTURAL_EVIDENCE_SOURCE = "intervention"
    ANCHOR_MODES = ("none", "h1_fast")  # h=1 由锚点定义（见类注释）

    def __init__(self, enabled: bool = True,
                 hidden_posterior_enabled: bool = True):
        super().__init__(enabled)
        # 位移计数：key=(color, shape) -> Counter[位移类别]
        self.displacement_counts: dict[tuple, Counter] = defaultdict(Counter)
        # 条件位移计数：key=(color, shape, mass)，节点激活后参与预测；
        # 激活前亦影子计数（数据已收集，结构变更是激活条件通路）
        self.conditional_counts: dict[tuple, Counter] = defaultdict(Counter)
        # 池化影子计数（增量 18）：同色/同形边际，池化节点激活前
        # 亦收集，激活后作邻居先验来源。
        self.color_displacement_counts: dict[int, Counter] = \
            defaultdict(Counter)
        self.shape_displacement_counts: dict[int, Counter] = \
            defaultdict(Counter)
        # 增量 24 候选形态影子计数（激活前亦收集，同 conditional
        # 口径）：key=(color, shape, hidden_bin/neighbor_present)
        self.hidden_bin_counts: dict[tuple, Counter] = defaultdict(Counter)
        self.interaction_counts: dict[tuple, Counter] = defaultdict(Counter)
        # 最近一次转移的预测时点后验边际（智能体留档事件特征用；
        # 计算已在 update_from_transition 内按枚举扫描记账）
        self.last_hidden_marginal_p1_pre: Optional[float] = None
        self.last_hidden_bin_pre: Optional[int] = None
        self.active_nodes: set[str] = set()
        # 联动计数：key=color -> [联动发生次数, 总次数]
        self.linkage_counts: dict[int, list[int]] = defaultdict(lambda: [0, 0])
        # 隐藏条件软计数（增量 9）：按后验边际加权，跨回合保留
        # key=(color, shape, mass, h) -> Counter[位移类别]（浮点权重）
        self.hidden_displacement_counts: dict[tuple, Counter] = \
            defaultdict(Counter)
        # key=(color, h) -> [联动软计数, 总软计数]
        self.hidden_linkage_counts: dict[tuple, list[float]] = \
            defaultdict(lambda: [0.0, 0.0])
        self.hidden_posterior_enabled = hidden_posterior_enabled
        self._hidden_obj_ids: list[int] = []
        # 假设剖面：(联动模式, 锚点模式, 隐藏赋值元组, 对数权重)
        self._hidden_hypotheses: list[tuple] = []
        self.hidden_posterior_truncated = False
        self.hidden_observation_count = 0
        self.reset_hidden_posterior()
        self.nodes: set[str] = {"color", "shape", "mass", "position"}
        self.edges: set[tuple[str, str]] = {("push", "position")}
        # toggle 结果计数（增量 17）：key=(color, shape)，类别为目标
        # 即时位移（有符号和，钳制 -2..2）。试点发现 toggle 分布
        # 硬编码致平凡最优，改为与 push 同口径计数学习。
        self.toggle_counts: dict[tuple, Counter] = defaultdict(Counter)
        self.toggle_linkage_counts: dict[int, list[int]] = defaultdict(lambda: [0, 0])
        self.provenance: dict[str, str] = {}  # 规律 -> 自验证/观察推断/借入
        self.version = 0
        # 残差来源登记（增量 45，S10 诊断先行 (i) 只登记不提交）：
        # residual_history 与 residual_sources 等长平行登记；来源
        # 只认 intervention/observation/pretrain/unspecified。
        # 结构诊断触发与沙盒改善证据只认 intervention——观察期
        # 残差（纯观察无干预证据支撑因果归因）、预训练残差与
        # 未标注残差一律只登记供呈现、不触发不提交（fail-closed：
        # 直接给 residual_history 赋值而无来源登记的旧式残差按
        # unspecified 处理，见 residual_records）。
        self.residual_history: list[float] = []
        self.residual_sources: list[str] = []

    # ---------- 隐藏类别后验（增量 9，ntps-proto M6 剖面思想） ----------
    def reset_hidden_posterior(self) -> None:
        """回合开始重置后验剖面（物体身份/隐藏类别每回合重抽）。

        隐藏条件软计数不重置（跨回合学习状态，与位移计数一致）。
        """
        self._hidden_obj_ids = []
        self.hidden_posterior_truncated = False
        self.hidden_observation_count = 0
        log_prior = -math.log(len(self.LINKAGE_MODES)
                              * len(self.ANCHOR_MODES))
        self._hidden_hypotheses = [
            (link, anchor, (), log_prior)
            for link in self.LINKAGE_MODES for anchor in self.ANCHOR_MODES]

    def _charge_hidden_enumeration(self, hypotheses: int) -> None:
        """枚举计算记账（增量 10）：按实际假设数收费进总账。"""
        if self.hidden_posterior_enabled and hypotheses > 0:
            self._charge("hidden_posterior_per_hypothesis", hypotheses)

    def register_hidden_objects(self, obj_ids) -> None:
        """登记回合内物体 id，联合赋值空间随新物体扩增（均匀分裂）。"""
        if not self.hidden_posterior_enabled:
            return
        for oid in obj_ids:
            if oid in self._hidden_obj_ids:
                continue
            if len(self._hidden_obj_ids) >= self.HIDDEN_MAX_OBJECTS:
                # 超枚举上限：明示截断，该物体边际恒均匀，不静默假装推断
                self.hidden_posterior_truncated = True
                continue
            self._hidden_obj_ids.append(oid)
            expanded = []
            for link, anchor, assignment, log_w in self._hidden_hypotheses:
                for h in range(self.HIDDEN_CARDINALITY):
                    expanded.append((link, anchor, assignment + (h,),
                                     log_w - math.log(self.HIDDEN_CARDINALITY)))
            self._hidden_hypotheses = expanded
            # 扩增枚举按新假设总数记账（增量 10）
            self._charge_hidden_enumeration(len(expanded))

    def _hidden_weights(self) -> list[float]:
        # 权重归一化扫描全部假设，按假设数记账（增量 10）；
        # 边际/同类/模式查询各调用一次即各扫一次，如实收费。
        self._charge_hidden_enumeration(len(self._hidden_hypotheses))
        log_ws = [h[3] for h in self._hidden_hypotheses]
        peak = max(log_ws)
        ws = [math.exp(w - peak) for w in log_ws]
        total = sum(ws)
        return [w / total for w in ws]

    def hidden_marginal(self, obj_id: int) -> tuple[float, float]:
        """单物体隐藏类别边际后验 (P(h=0), P(h=1))；未登记/消融为均匀。"""
        if not self.hidden_posterior_enabled \
                or obj_id not in self._hidden_obj_ids:
            return (0.5, 0.5)
        idx = self._hidden_obj_ids.index(obj_id)
        p1 = sum(w for w, hyp in zip(self._hidden_weights(),
                                     self._hidden_hypotheses)
                 if hyp[2][idx] == 1)
        return (1.0 - p1, p1)

    def same_hidden_probability(self, obj_a: int, obj_b: int) -> float:
        """两物体同隐藏类别的后验概率（联动证据定的相对划分）。"""
        if not self.hidden_posterior_enabled \
                or obj_a not in self._hidden_obj_ids \
                or obj_b not in self._hidden_obj_ids:
            return 0.5
        ia = self._hidden_obj_ids.index(obj_a)
        ib = self._hidden_obj_ids.index(obj_b)
        return sum(w for w, hyp in zip(self._hidden_weights(),
                                       self._hidden_hypotheses)
                   if hyp[2][ia] == hyp[2][ib])

    def _mode_posterior(self, position: int, modes: tuple) -> dict:
        out = {m: 0.0 for m in modes}
        if not self.hidden_posterior_enabled:
            return {m: 1.0 / len(modes) for m in modes}
        for w, hyp in zip(self._hidden_weights(), self._hidden_hypotheses):
            out[hyp[position]] += w
        return out

    def linkage_mode_posterior(self) -> dict:
        return self._mode_posterior(0, self.LINKAGE_MODES)

    def anchor_mode_posterior(self) -> dict:
        return self._mode_posterior(1, self.ANCHOR_MODES)

    def hidden_posterior_summary(self) -> dict:
        """后验剖面摘要（留档呈现；智能体内部状态，非判定依据）。

        权重只归一化扫描一次（增量 10 记账口径）：边际与模式
        后验均由同一份权重算出，不逐物体重复枚举。
        """
        if self.hidden_posterior_enabled:
            weights = self._hidden_weights()
            marginals = {}
            for idx, oid in enumerate(self._hidden_obj_ids):
                p1 = sum(w for w, hyp in zip(weights,
                                             self._hidden_hypotheses)
                         if hyp[2][idx] == 1)
                marginals[str(oid)] = [1.0 - p1, p1]
            linkage = {m: 0.0 for m in self.LINKAGE_MODES}
            anchor = {m: 0.0 for m in self.ANCHOR_MODES}
            for w, hyp in zip(weights, self._hidden_hypotheses):
                linkage[hyp[0]] += w
                anchor[hyp[1]] += w
        else:
            marginals = {}
            linkage = {m: 1.0 / len(self.LINKAGE_MODES)
                       for m in self.LINKAGE_MODES}
            anchor = {m: 1.0 / len(self.ANCHOR_MODES)
                      for m in self.ANCHOR_MODES}
        return {
            "enabled": self.hidden_posterior_enabled,
            "marginals": marginals,
            "linkage_mode_posterior": linkage,
            "anchor_mode_posterior": anchor,
            "observation_count": self.hidden_observation_count,
            "truncated": self.hidden_posterior_truncated,
            "epsilon": self.HIDDEN_EPSILON,
            "note": "假设族内剖面后验，未经嵌套零模型/失配校准，"
                    "不得作判定依据（O2/M6b/M6c）",
        }

    def update_hidden_posterior(self, target_id: int, target_color: int,
                                displacement: Optional[int] = None,
                                linkage_observations=()) -> dict:
        """以一次可见转移更新隐藏后验剖面，返回摘要。

        linkage_observations: 可迭代 dict {obj_id, color, moved, censored}；
        censored=True（被阻挡/相邻链式混杂/被拿起）不计似然。
        displacement=None 表示无锚点观测（如 toggle 即时步）。
        无有效观测时后验不变（无信号不虚假集中）。
        """
        if not self.hidden_posterior_enabled:
            return self.hidden_posterior_summary()
        self.register_hidden_objects(
            [target_id] + [o["obj_id"] for o in linkage_observations])
        if target_id not in self._hidden_obj_ids:
            return self.hidden_posterior_summary()
        usable = [o for o in linkage_observations
                  if not o.get("censored")
                  and o["obj_id"] in self._hidden_obj_ids
                  and o["obj_id"] != target_id]
        if displacement is None and not usable:
            return self.hidden_posterior_summary()
        eps = self.HIDDEN_EPSILON
        log_match, log_mismatch = math.log(1.0 - eps), math.log(eps)
        t_idx = self._hidden_obj_ids.index(target_id)
        updated = []
        for link, anchor, assignment, log_w in self._hidden_hypotheses:
            ll = log_w
            if displacement is not None:
                if anchor == "none":
                    expected = 1
                else:  # h1_fast：h=1 为锚点阳性类（标签约定）
                    expected = 2 if assignment[t_idx] == 1 else 1
                ll += log_match if displacement == expected else log_mismatch
            for o in usable:
                o_idx = self._hidden_obj_ids.index(o["obj_id"])
                if link == "none":
                    expected_moved = False
                elif link == "color":
                    expected_moved = o["color"] == target_color
                else:  # hidden
                    expected_moved = assignment[o_idx] == assignment[t_idx]
                ll += log_match if bool(o["moved"]) == expected_moved \
                    else log_mismatch
            updated.append((link, anchor, assignment, ll))
        self._hidden_hypotheses = updated
        self.hidden_observation_count += 1
        # 似然更新扫描全部假设，按假设数记账（增量 10；原平价
        # 并入 scm_update 的口径作废，计数更新仍由调用方另记）
        self._charge_hidden_enumeration(len(updated))
        return self.hidden_posterior_summary()

    @staticmethod
    def dist_from_counts(counts: Counter,
                         prior_dist: Optional[dict] = None,
                         prior_total: Optional[float] = None
                         ) -> dict[str, float]:
        # Laplace 平滑，先验偏向位移 1 格（无规则时的默认物理）。
        # prior_dist/prior_total（增量 18）：池化节点以邻居经验
        # 分布替换先验均值（总量不变）；后验混合两分量各分
        # 一半先验总量，避免双份先验把混合分布拉回先验、钝化
        # 学习锐度（试点 C 分布熵高于 G 的来源之一）。
        if prior_dist is None:
            prior = {"-2": 0.5, "-1": 0.5, "0": 1.0, "1": 3.0, "2": 0.5}
            if prior_total is not None:
                scale = prior_total / sum(prior.values())
                prior = {c: v * scale for c, v in prior.items()}
        else:
            total = (StructuralCausalModel.PRIOR_TOTAL
                     if prior_total is None else prior_total)
            prior = {c: total * prior_dist.get(c, 0.0)
                     for c in DISPLACEMENT_CATEGORIES}
        dist = {c: (counts.get(c, 0) + prior[c]) for c in DISPLACEMENT_CATEGORIES}
        s = sum(dist.values())
        return {k: v / s for k, v in dist.items()}

    def pooled_prior_dist(self, color: int, shape: int) -> dict[str, float]:
        """邻居池化先验（增量 18）：同色异形 + 同形异色计数。

        本格计数从两侧边际中扣除，不重复使用本格数据冒充先验；
        邻居为空时退化默认先验。只读影子计数，不收费（预测
        本身已收 scm_predict）。
        """
        cell = self.displacement_counts.get((color, shape), Counter())
        neighbor: Counter = Counter()
        for source in (self.color_displacement_counts.get(color, Counter()),
                       self.shape_displacement_counts.get(shape, Counter())):
            for cat, n in source.items():
                neighbor[cat] += n
        for cat, n in cell.items():
            neighbor[cat] = max(0.0, neighbor.get(cat, 0) - 2 * n)
        return self.dist_from_counts(neighbor)

    def predict_displacement(self, color: int, shape: int,
                             mass: Optional[int] = None,
                             obj_id: Optional[int] = None,
                             neighbor_present: Optional[bool] = None
                             ) -> dict[str, float]:
        counts = self.displacement_counts.get((color, shape), Counter())
        # 结构分格节点优先权（增量 24）：隐藏后验条件 > 交互边 >
        # mass 条件；分格计数充足（≥CONDITIONAL_MIN_COUNT）才
        # 接管，且接管后跳过下方软计数混合——否则混合恒覆盖
        # 分格分布，节点提交了也不改变活预测（筛选改变率与活
        # 路径脱节）。池化节点仍只作先验层与分格共存。
        structural_split = False
        if self.HIDDEN_CONDITIONAL_NODE in self.active_nodes \
                and obj_id is not None and self.hidden_posterior_enabled:
            self.register_hidden_objects([obj_id])
            # 边际扫描按枚举记账延续（增量 10 口径）
            bin_pre = 1 if self.hidden_marginal(obj_id)[1] >= 0.5 else 0
            split = self.hidden_bin_counts.get(
                (color, shape, bin_pre), Counter())
            if sum(split.values()) >= self.CONDITIONAL_MIN_COUNT:
                counts = split
                structural_split = True
        if not structural_split \
                and self.INTERACTION_EDGE_NODE in self.active_nodes \
                and neighbor_present:
            # 非对称接管（增量 25）：无邻居回退基线路径（含软
            # 混合），不被碎片化分格接管，见节点定义注释。
            split = self.interaction_counts.get(
                (color, shape, 1), Counter())
            if sum(split.values()) >= self.CONDITIONAL_MIN_COUNT:
                counts = split
                structural_split = True
        if not structural_split \
                and self.CONDITIONAL_NODE in self.active_nodes \
                and mass is not None:
            cond = self.conditional_counts.get((color, shape, mass), Counter())
            if sum(cond.values()) >= self.CONDITIONAL_MIN_COUNT:
                counts = cond  # 新节点进入预测路径（审查修复第 5 条）
        prior_dist = self.pooled_prior_dist(color, shape) \
            if self.POOLED_NODE in self.active_nodes else None
        dist = self.dist_from_counts(counts, prior_dist=prior_dist)
        # 后验混合（增量 9）：隐藏条件软计数充足时，按该物体边际
        # 后验混合两类位移分布；不足/消融/未登记回退边际口径。
        # 两分量各分一半先验总量（增量 18，见 dist_from_counts）。
        # 结构分格节点接管时不混合（增量 24 优先权，见上）。
        if not structural_split \
                and self.hidden_posterior_enabled and obj_id is not None \
                and mass is not None:
            self.register_hidden_objects([obj_id])
            soft = [self.hidden_displacement_counts.get(
                (color, shape, mass, h), Counter())
                for h in range(self.HIDDEN_CARDINALITY)]
            if sum(sum(c.values()) for c in soft) \
                    >= self.HIDDEN_MIN_SOFT_COUNT:
                marginal = self.hidden_marginal(obj_id)
                dist = {cat: sum(
                    marginal[h] * self.dist_from_counts(
                        soft[h], prior_dist=prior_dist,
                        prior_total=self.PRIOR_TOTAL
                        / self.HIDDEN_CARDINALITY)[cat]
                    for h in range(self.HIDDEN_CARDINALITY))
                    for cat in DISPLACEMENT_CATEGORIES}
        self._charge("scm_predict")
        return dist

    def predict_trigger(self, color: int,
                        obj_id: Optional[int] = None) -> float:
        hit, total = self.linkage_counts.get(color, [0, 0])
        base = (hit + 1) / (total + 2)
        if not self.hidden_posterior_enabled or obj_id is None:
            return base
        self.register_hidden_objects([obj_id])
        soft = [self.hidden_linkage_counts.get((color, h), [0.0, 0.0])
                for h in range(self.HIDDEN_CARDINALITY)]
        if sum(s[1] for s in soft) < self.HIDDEN_MIN_SOFT_COUNT:
            return base
        marginal = self.hidden_marginal(obj_id)
        return sum(marginal[h] * (soft[h][0] + 1) / (soft[h][1] + 2)
                   for h in range(self.HIDDEN_CARDINALITY))

    # toggle 先验（增量 17）：弱对称先验偏向不动，但不写死置信度；
    # 计数积累后分布 sharpen、epistemic 随样本衰减（decompose 口径）。
    TOGGLE_PRIOR = {"-2": 0.25, "-1": 0.5, "0": 2.0, "1": 0.5, "2": 0.25}

    def predict_toggle(self, color: int, shape: int) -> tuple[dict[str, float], int]:
        """toggle 即时位移分布由对账历史计数学习（增量 17）。

        返回 (分布, 该类样本数)。Mlin 复核：toggle 可学习量只有
        即时位移/联动两通道，延迟效应（R5）不在即时结果内，
        信息增益不得按完整规则探针计——候选侧对 IG 封顶。
        """
        counts = self.toggle_counts.get((color, shape), Counter())
        dist = {c: counts.get(c, 0) + self.TOGGLE_PRIOR[c]
                for c in DISPLACEMENT_CATEGORIES}
        total = sum(dist.values())
        self._charge("scm_predict")
        return {k: v / total for k, v in dist.items()}, int(sum(counts.values()))

    def update_toggle(self, color: int, shape: int, displacement: int,
                      linked: bool) -> float:
        """toggle 对账更新：先预测后学习，返回解释残差。"""
        dist, _ = self.predict_toggle(color, shape)
        cat = str(max(-2, min(2, displacement)))
        residual = -math.log(max(dist.get(cat, 1e-9), 1e-9))
        self.toggle_counts[(color, shape)][cat] += 1
        rec = self.toggle_linkage_counts[color]
        rec[1] += 1
        if linked:
            rec[0] += 1
        self.provenance[f"toggle[{color},{shape}]"] = "self_verified"
        self._charge("scm_update")
        return residual

    def update_from_transition(self, color: int, shape: int,
                               displacement: int, linked: bool,
                               mass: Optional[int] = None,
                               obj_id: Optional[int] = None,
                               linkage_observations=(),
                               neighbor_present: Optional[bool] = None,
                               residual_source: str = "unspecified"
                               ) -> float:
        """参数更新并返回解释残差（预测概率的负对数）。

        residual_source（增量 45）：残差来源登记，缺省
        unspecified（fail-closed，不触发结构诊断）；智能体干预
        路径显式传 intervention、预训练路径传 pretrain。观察期
        若将来有残差通道必须传 observation——只登记不提交。

        obj_id/linkage_observations 给定时同步更新隐藏后验剖面
        （增量 9）并按更新后边际软计数隐藏条件分布；残差按更新前
        预测计算（先预测后学习，不偷看结果）。
        增量 24 影子计数：hidden_bin 取**更新前**边际二分
        （边际扫描按枚举记账延续，不免费），neighbor_present
        由智能体按干预前观测传入；两者只进影子计数与事件特征，
        筛选存活前不改变预测路径。
        """
        dist = self.predict_displacement(
            color, shape, mass, obj_id=obj_id,
            neighbor_present=neighbor_present)
        cat = str(max(-2, min(2, displacement)))
        residual = -math.log(max(dist.get(cat, 1e-9), 1e-9))
        # 预测时点边际（后验更新前）：分格特征防结果泄漏
        self.last_hidden_marginal_p1_pre = None
        self.last_hidden_bin_pre = None
        if obj_id is not None and self.hidden_posterior_enabled:
            self.register_hidden_objects([obj_id])
            p1_pre = self.hidden_marginal(obj_id)[1]
            self.last_hidden_marginal_p1_pre = p1_pre
            self.last_hidden_bin_pre = 1 if p1_pre >= 0.5 else 0
        if obj_id is not None:
            self.update_hidden_posterior(
                obj_id, color, displacement=displacement,
                linkage_observations=linkage_observations)
        self.displacement_counts[(color, shape)][cat] += 1
        self.color_displacement_counts[color][cat] += 1
        self.shape_displacement_counts[shape][cat] += 1
        if mass is not None:
            self.conditional_counts[(color, shape, mass)][cat] += 1
            if obj_id is not None and self.hidden_posterior_enabled:
                marginal = self.hidden_marginal(obj_id)
                for h in range(self.HIDDEN_CARDINALITY):
                    if marginal[h] > 0:
                        self.hidden_displacement_counts[
                            (color, shape, mass, h)][cat] += marginal[h]
        rec = self.linkage_counts[color]
        rec[1] += 1
        if linked:
            rec[0] += 1
        if obj_id is not None and self.hidden_posterior_enabled:
            marginal = self.hidden_marginal(obj_id)
            for h in range(self.HIDDEN_CARDINALITY):
                soft = self.hidden_linkage_counts[(color, h)]
                soft[1] += marginal[h]
                if linked:
                    soft[0] += marginal[h]
        # 增量 24 影子计数（候选形态筛选/提交种子来源）
        if self.last_hidden_bin_pre is not None:
            self.hidden_bin_counts[
                (color, shape, self.last_hidden_bin_pre)][cat] += 1
        if neighbor_present is not None:
            self.interaction_counts[
                (color, shape, int(bool(neighbor_present)))][cat] += 1
        self.provenance[f"displacement[{color},{shape}]"] = "self_verified"
        self.record_residual(residual, residual_source)
        self._charge("scm_update")
        return residual

    def record_residual(self, residual: float,
                        source: str = "unspecified") -> None:
        """登记一条残差及其来源（增量 45，S10 诊断先行）。

        未知来源大声抛错、不静默归类；observation/pretrain/
        unspecified 只登记供诊断呈现，永不触发结构提交。
        """
        if source not in self.RESIDUAL_SOURCES:
            raise ValueError(f"未登记残差来源: {source!r}，"
                             f"只认 {self.RESIDUAL_SOURCES}")
        self.residual_history.append(float(residual))
        self.residual_sources.append(source)

    def residual_records(self) -> list[tuple[float, str]]:
        """(残差, 来源) 全登记；无来源登记的残差按 unspecified。

        直接赋值 residual_history（旧测试/外部代码）而未同步
        residual_sources 时，缺口一律 unspecified——不冒充干预
        证据（fail-closed）。来源表长于残差表属登记损坏，大声
        抛错不静默截断。
        """
        if len(self.residual_sources) > len(self.residual_history):
            raise ValueError("residual_sources 长于 residual_history，"
                             "残差来源登记损坏")
        sources = list(self.residual_sources) + ["unspecified"] * (
            len(self.residual_history) - len(self.residual_sources))
        return list(zip(self.residual_history, sources))

    def intervention_residuals(self) -> list[float]:
        """仅干预来源残差（结构诊断触发的唯一输入，增量 45）。"""
        return [r for r, s in self.residual_records()
                if s == self.STRUCTURAL_EVIDENCE_SOURCE]

    def residual_counts_by_source(self) -> dict:
        counts = {s: 0 for s in self.RESIDUAL_SOURCES}
        for _r, s in self.residual_records():
            counts[s] += 1
        return counts

    def prediction_stability(self, window: int = 20) -> float:
        # 只认干预残差（增量 45）：观察/预训练/未标注残差不进
        # 稳态呈现口径，防观察信号冒充干预学习状态。
        recent = self.intervention_residuals()[-window:]
        if not recent:
            return 0.5
        return 1.0 / (1.0 + sum(recent) / len(recent))

    def snapshot(self) -> dict:
        return {"nodes": set(self.nodes), "edges": set(self.edges),
                "version": self.version,
                "active_nodes": set(self.active_nodes),
                "conditional_counts": {k: Counter(v) for k, v in
                                       self.conditional_counts.items()}}

    def restore(self, snap: dict) -> None:
        self.nodes = set(snap["nodes"])
        self.edges = set(snap["edges"])
        self.version = snap["version"]
        self.active_nodes = set(snap.get("active_nodes", set()))
        self.conditional_counts = defaultdict(
            Counter, {k: Counter(v) for k, v in
                      snap.get("conditional_counts", {}).items()})


class UncertaintyEstimator(Module):
    """不确定性估计与校准（规格 3.7）：epistemic/aleatoric 分解、弃权信号。

    弃权阈值（审查修复第 6 条）：预测分布最大概率低于
    ABSTAIN_CONFIDENCE_THRESHOLD 时建议弃权。先验分布最大概率约
    0.545（位移 1 格先验 3/5.5），阈值 0.55 使未学习类别可触发
    弃权、计数 sharpen 后自然停止；弃权率 30% 上限由智能体前缀
    配额强制（agent.py），选择性（弃权/未弃权置信度分布）由
    runner 报告。阈值为代码层约定，正式版须随协议冻结。

    频率校准（增量 11）：对 top-label 置信度做 Platt scaling
    （logit 空间仿射 a·logit(p)+b，Newton 法拟合、向恒等映射
    (a=1,b=0) 的 L2 先验正则）。选 Platt 不选等距回归的理由：
    在线样本量小（干预 ≤40/回合、跨关携带），等距回归分箱后
    每箱样本饥饿、阶梯函数易过拟合且外推恒定；Platt 仅
    2 参数、单调平滑、小样本稳定，代价是只能修正单调的
    系统性过/欠自信，修不了非单调失校准（如实标注）。
    Platt 只作用于置信度标量与弃权判定（阈值 0.55 在校准后
    空间解释）。增量 21 起分布级温度校准落地：登记分布经
    p^γ 重归一（γ 由自身对账历史在线拟合，见
    calibrate_distribution），原始分布另行留档；学习计数仍
    用原始分布对账，不让校准反馈污染计数。

    温度与 Platt 串联纪律（增量 22，附录草案 E.7）：顺序
    固定不可交换——原始分布 → 温度校准（分布级）→ 校准后
    分布的 top-label 置信度 → Platt（标量级）→ 弃权判定/
    ECE 校准列。两者拟合数据分离、残差不互吃：温度只在
    distribution_history（原始分布, 实际类别）上以 NLL
    拟合 γ，吃分布锐度残差；Platt 只在 confidence_history
    （预测时点温度后置信度, 是否正确）上拟合，吃温度校准
    后剩下的 top-label 频率残差。Platt 输入恒为温度后
    置信度（温度未拟合/消融关闭时温度为恒等、输入即原始
    置信度），绝不以原始置信度训练再作用于温度后置信度
    ——同一欠/过自信残差会被两级各修一遍、串联后过冲
    （增量 21 的并行口径正是此风险：Platt 拟合原始置信度、
    与温度各走一通道，弃权信念与登记信念不一致）。温度
    拟合不读 Platt 输出，Platt 拟合不读原始分布，两历史
    同源事件、不同口径。γ 变更后旧 Platt 历史是当时实际
    面对的温度后置信度流（预测时点口径、样本外），不回算
    重写；Platt 每 10 条重拟合自适应新流。串联应用每预测
    一次记 uncertainty_decompose 一次（折算既有项、不升版
    常数表）；两级拟合各按自身历史长度记
    calibration_fit_per_sample。消融：temperature 关闭时
    Platt 输入退化原始置信度（隔离温度）；calibration 关闭
    两级同关恒等（G 纯度）；serial=False 为增量 21 并行
    口径消融臂（Platt 拟合/作用原始置信度），只供归因。
    无数据/样本不足/单类结果时不拟合、恒等映射并明示状态，
    不虚假校准。拟合只用预测时点之前的历史（record_outcome
    后按间隔重拟合），校准后置信度为样本外量，ECE 留档
    原始/校准双列（runner）。

    遗忘加权（增量 33，附录草案 E.8）：两级拟合损失均按
    样本年龄指数衰减加权（半衰期 CALIBRATION_HALF_LIFE），
    使 γ/Platt 跟踪当前校准缺口而非平均历史——增量 32
    诊断全历史拟合在非平稳学习者上结构性滞后（缺口衰减
    至约 0 而 γ 陈旧锐化过冲）。串联顺序与拟合数据分离
    不变；forgetting_enabled=False 为全历史消融臂，逐字
    复现旧口径。拟合扫描仍遍历全历史、记账 units=n 不变
    （不因加权静默省费），有效样本量进留档。
    """

    name = "uncertainty"
    ABSTAIN_CONFIDENCE_THRESHOLD = 0.55
    ABSTENTION_RATE_CAP = 0.30  # 协议 6.5 弃权率上限
    # 校准约定常数（代码层约定，正式实验前须协议冻结）：
    # 冷启动门禁按原始条数判定（附录 E.2，增量 34 补明）：
    # ESS/加权类别权重和只留档，不参与门禁或重拟合触发
    CALIBRATION_MIN_SAMPLES = 20      # 原始历史少于此不拟合
    CALIBRATION_MIN_PER_CLASS = 3     # 原始正/负类各至少此数
    CALIBRATION_REFIT_INTERVAL = 10   # 每新增此数原始结果重拟合
    CALIBRATION_PRIOR_WEIGHT = 2.0    # 向恒等映射的 L2 先验权重
    # 增量 33 遗忘加权拟合（附录草案 E.8）：γ 与 Platt 两级
    # 拟合均按样本年龄指数衰减加权，半衰期 200 条对账结果。
    # 量级依据（增量 34 补明）：满额干预 40 条/回合时约
    # 5 回合年龄尺度（与增量 32 冷启动收益尺度同量级）、
    # 正式一关上限 1200 条的 1/6、总权重上限约 289、
    # ESS 上限约 577；是事前量级约定，不是扫描选出的
    # 最优值。依据增量 32 诊断：全历史拟合在非平稳学习者
    # 上结构性滞后（γ 稳定约 1.5–1.6 而原始欠自信缺口
    # 衰减至约 0，陈旧锐化过冲）。未做参数扫描，计调参
    # 1 次（累计 24/50，见 docs/pilot-2026-12-25.md §0）；
    # 此后扫候选半衰期并以结果保留/改动/确认者计调参
    # （附录 E.8）。代码层约定待 v1.4 附录 E.8 冻结。
    # forgetting_enabled=False 为全历史消融臂。
    CALIBRATION_HALF_LIFE = 200.0
    # 增量 22 串联纪律 + 增量 33 遗忘加权：定义变更升版
    # （旧 platt-v2/temperature-v1 结论只对全历史拟合口径）
    CALIBRATION_VERSION = "platt-v3-forgetting-draft"
    CALIBRATION_CHAIN = "temperature->platt-residual"
    UNCALIBRATED_VERSION = "uncalibrated-v0"
    # 分布温度校准（增量 21）：γ 界与版本，代码层约定待冻结
    TEMPERATURE_MIN = 0.5
    TEMPERATURE_MAX = 3.0
    TEMPERATURE_VERSION = "temperature-v2-forgetting-draft"

    def __init__(self, enabled: bool = True,
                 abstain_threshold: float = ABSTAIN_CONFIDENCE_THRESHOLD,
                 calibration_enabled: bool = True,
                 temperature_enabled: bool = True,
                 forgetting_enabled: bool = True,
                 half_life: float = CALIBRATION_HALF_LIFE):
        super().__init__(enabled)
        self.abstain_threshold = abstain_threshold
        self.calibration_enabled = calibration_enabled
        self.temperature_enabled = temperature_enabled
        self.forgetting_enabled = forgetting_enabled
        self.half_life = half_life
        self.calibration_version = self.UNCALIBRATED_VERSION
        self.confidence_history: list[tuple[float, bool]] = []
        self._platt_a = 1.0
        self._platt_b = 0.0
        self._fitted_at_n = 0
        self._calibration_status = (
            "insufficient_data" if calibration_enabled else "disabled")
        # 分布温度校准状态（增量 21）：原始分布-结果对账历史
        self.distribution_history: list[tuple[dict, str]] = []
        self._temperature_gamma = 1.0
        self._temperature_fitted_at_n = 0
        self._temperature_status = (
            "insufficient_data"
            if calibration_enabled and temperature_enabled
            else "disabled")

    @staticmethod
    def entropy(dist: dict[str, float]) -> float:
        return -sum(p * math.log(p) for p in dist.values() if p > 0)

    def decompose(self, dist: dict[str, float], sample_count: int) -> tuple[float, float]:
        """初稿近似：epistemic 随样本量衰减，余量为 aleatoric。
        TODO: 正式版用集成方差/贝叶斯近似（规格 3.7）。"""
        total = self.entropy(dist)
        epistemic = total / (1.0 + sample_count)
        self._charge("uncertainty_decompose")
        return epistemic, max(0.0, total - epistemic)

    # ---------- 遗忘加权（增量 33，附录草案 E.8） ----------
    def _fit_weights(self, n: int) -> list[float]:
        """拟合样本权重：最新条目权重 1，年龄每半衰期减半。

        forgetting_enabled=False（全历史消融臂）恒为 1，逐字
        复现增量 32 前拟合口径。权重不归一化：总权重随历史
        增长收敛于 half_life/ln2≈289，先验权重相对量级与
        全历史 n≈289 时同口径，冷启动期（n≪半衰期）权重
        近 1、行为与全历史近等，冷启动收益不被窗口截断。
        样本不足/单类门禁仍按原始条数判定（与增量 32 前
        同口径，隔离加权本身效应），权重只进损失函数；
        ESS 与加权类别权重和只留档。注意原始门禁不保证
        近期类别支持充足（旧少数类权重可近于 0），限制
        明示于附录 E.2，H 与门禁口径须联合冻结。
        """
        if not self.forgetting_enabled or n == 0:
            return [1.0] * n
        return [0.5 ** ((n - 1 - i) / self.half_life)
                for i in range(n)]

    @staticmethod
    def _effective_sample_size(weights: list[float]) -> float:
        """ESS=(Σw)²/Σw²，留档呈现拟合实际信息量。"""
        if not weights:
            return 0.0
        total = sum(weights)
        return total * total / sum(w * w for w in weights)

    # ---------- 频率校准（增量 11，Platt scaling） ----------
    @staticmethod
    def _logit(p: float) -> float:
        p = min(max(p, 1e-6), 1.0 - 1e-6)
        return math.log(p / (1.0 - p))

    @staticmethod
    def _sigmoid(z: float) -> float:
        if z >= 0:
            return 1.0 / (1.0 + math.exp(-z))
        e = math.exp(z)
        return e / (1.0 + e)

    def calibrate_confidence(self, raw: float) -> float:
        """原始置信度→校准后置信度；未拟合/消融关闭时恒等。"""
        if not self.calibration_enabled or \
                self.calibration_version != self.CALIBRATION_VERSION:
            return raw
        return self._sigmoid(self._platt_a * self._logit(raw) + self._platt_b)

    def fit_calibration(self) -> dict:
        """在历史 (置信度, 是否正确) 上拟合 Platt 参数。

        样本不足/单类时不拟合、保持恒等并明示状态（不虚假
        校准）；拟合计算按历史长度记入常数表独立项
        calibration_fit_per_sample（增量 12，升版 v3 表、
        哈希变更须随协议 v1.4 整表重新冻结）。
        数据纪律：只读 confidence_history——智能体自身已执行
        干预的预测-结果对账（agent.py record_outcome 唯一
        入口），条目为预测时点温度后置信度（增量 22 串联
        纪律，Platt 只吃温度后残差）；不读原始分布历史、
        沙盒留出集、探索留出集、封存集/R8、
        金标准期望或评估方 ECE（防泄漏测试钉住，
        tests/test_calibration.py）。
        返回 calibration_summary()。
        """
        hist = self.confidence_history
        n = len(hist)
        if not self.calibration_enabled:
            self._calibration_status = "disabled"
            return self.calibration_summary()
        n_pos = sum(1 for _, c in hist if c)
        if n < self.CALIBRATION_MIN_SAMPLES or \
                min(n_pos, n - n_pos) < self.CALIBRATION_MIN_PER_CLASS:
            self._calibration_status = "insufficient_data"
            return self.calibration_summary()
        xs = [self._logit(p) for p, _ in hist]
        ys = [1.0 if c else 0.0 for _, c in hist]
        # 增量 33：遗忘加权（全历史消融臂权重恒 1）
        ws = self._fit_weights(n)
        a, b = 1.0, 0.0
        lam = self.CALIBRATION_PRIOR_WEIGHT

        def loss(aa: float, bb: float) -> float:
            total = 0.5 * lam * ((aa - 1.0) ** 2 + bb ** 2)
            for x, y, wgt in zip(xs, ys, ws):
                q = min(max(self._sigmoid(aa * x + bb), 1e-12), 1 - 1e-12)
                total -= wgt * (y * math.log(q)
                                + (1 - y) * math.log(1 - q))
            return total

        for _ in range(50):  # Newton 法 + 回溯线搜索防步长过冲发散
            ga = lam * (a - 1.0)
            gb = lam * b
            haa = lam
            hab = 0.0
            hbb = lam
            for x, y, wgt in zip(xs, ys, ws):
                q = self._sigmoid(a * x + b)
                d = wgt * (q - y)
                w = wgt * max(q * (1.0 - q), 1e-9)
                ga += d * x
                gb += d
                haa += w * x * x
                hab += w * x
                hbb += w
            det = haa * hbb - hab * hab
            if abs(det) < 1e-12:
                break
            da = (hbb * ga - hab * gb) / det
            db = (haa * gb - hab * ga) / det
            step = 1.0
            current = loss(a, b)
            while step > 1e-6 and loss(a - step * da, b - step * db) > current:
                step *= 0.5
            a -= step * da
            b -= step * db
            if abs(step * da) < 1e-10 and abs(step * db) < 1e-10:
                break
        # 拟合扫描成本（增量 12）：Newton 已实际运行，按历史
        # 长度记入独立常数项；斜率被拒也照常收费（计算已发生，
        # 不静默免费）。样本不足未运行 Newton 者不收费。
        self._charge("calibration_fit_per_sample", units=n)
        # 单调性守卫：斜率非正说明数据与置信度语义相悖，
        # 不采纳（保持恒等并明示），不让校准反转置信度序。
        if a <= 0:
            self._calibration_status = "rejected_nonpositive_slope"
            return self.calibration_summary()
        self._platt_a, self._platt_b = a, b
        self._fitted_at_n = n
        self.calibration_version = self.CALIBRATION_VERSION
        self._calibration_status = "fitted"
        return self.calibration_summary()

    def calibration_summary(self) -> dict:
        """校准状态留档：版本/参数/样本量/历史 ECE 双列。

        ece_*_history 为拟合所用历史上的样本内量（乐观），
        只作状态呈现；判定口径的 ECE 用 runner 按预测时点
        校准置信度算的样本外双列。
        """
        hist = self.confidence_history
        summary = {
            "calibration_enabled": self.calibration_enabled,
            "calibration_version": self.calibration_version,
            "calibration_status": self._calibration_status,
            "history_n": len(hist),
            "fitted_at_n": self._fitted_at_n,
            "platt_a": self._platt_a if
                self.calibration_version == self.CALIBRATION_VERSION else None,
            "platt_b": self._platt_b if
                self.calibration_version == self.CALIBRATION_VERSION else None,
            "abstain_threshold": self.abstain_threshold,
            "abstain_threshold_space": (
                "calibrated" if self.calibration_version
                == self.CALIBRATION_VERSION else "raw"),
            "temperature_status": self._temperature_status,
            "temperature_gamma": self._temperature_gamma
                if self._temperature_status == "fitted" else None,
            "temperature_version": self.TEMPERATURE_VERSION
                if self._temperature_status == "fitted"
                else self.UNCALIBRATED_VERSION,
            "temperature_history_n": len(self.distribution_history),
            "temperature_fitted_at_n": self._temperature_fitted_at_n,
            # 串联纪律留档（增量 22，附录 E.7）：顺序与各自拟合
            # 口径随状态呈现，改口径可由留档核对
            "calibration_chain": self.CALIBRATION_CHAIN,
            "platt_fit_input": "post_temperature_top_confidence",
            "temperature_fit_input": "raw_distribution_outcome",
            # 遗忘加权留档（增量 33，附录草案 E.8）：口径与
            # 有效样本量随状态呈现，全历史消融臂可由
            # forgetting_enabled=False 核对
            "forgetting_enabled": self.forgetting_enabled,
            "calibration_half_life": self.half_life
                if self.forgetting_enabled else None,
            "platt_effective_sample_size":
                self._effective_sample_size(
                    self._fit_weights(len(hist))),
            "temperature_effective_sample_size":
                self._effective_sample_size(
                    self._fit_weights(len(self.distribution_history))),
        }
        if hist:
            from . import metrics as _metrics
            raw = [p for p, _ in hist]
            correct = [c for _, c in hist]
            summary["ece_raw_history"] = \
                _metrics.expected_calibration_error(raw, correct)
            summary["ece_calibrated_history"] = \
                _metrics.expected_calibration_error(
                    [self.calibrate_confidence(p) for p in raw], correct)
        return summary


    # ---------- 分布温度校准（增量 21） ----------
    @property
    def temperature_gamma(self) -> float | None:
        return self._temperature_gamma \
            if self._temperature_status == "fitted" else None

    def calibrate_distribution(self, dist: dict[str, float]) -> dict[str, float]:
        """原始分布→温度校准分布 p^γ 重归一；未拟合/关闭恒等。

        γ>1 锐化（修欠自信）、γ<1 平坦化（修过自信）；单调
        变换保 argmax 与类别序，不改预测类别只改概率锐度。
        """
        if not self.calibration_enabled or \
                not self.temperature_enabled or \
                self._temperature_status != "fitted":
            return dict(dist)
        powered = {c: max(p, 0.0) ** self._temperature_gamma
                   for c, p in dist.items()}
        total = sum(powered.values())
        if total <= 0:
            return dict(dist)
        return {c: v / total for c, v in powered.items()}

    def fit_temperature(self) -> dict:
        """在自身原始分布-结果历史上拟合 γ（最小化 NLL）。

        数据纪律同 Platt：只读 distribution_history（agent
        record_distribution_outcome 唯一入口，原始分布口径，
        不读留出/封存/金标准/评估方量）。向 γ=1 的对数空间
        L2 先验正则（权重同 CALIBRATION_PRIOR_WEIGHT）防小
        样本锐化过冲；样本不足/单类不拟合恒等明示。拟合
        扫描按历史长度记 calibration_fit_per_sample 同项。
        黄金分割搜索（目标在 log γ 上近凸、界内确定性）。
        """
        hist = self.distribution_history
        n = len(hist)
        if not self.calibration_enabled or not self.temperature_enabled:
            self._temperature_status = "disabled"
            return self.calibration_summary()
        n_correct = sum(1 for d, cat in hist
                        if max(d, key=d.get) == cat)
        if n < self.CALIBRATION_MIN_SAMPLES or \
                min(n_correct, n - n_correct) \
                < self.CALIBRATION_MIN_PER_CLASS:
            self._temperature_status = "insufficient_data"
            return self.calibration_summary()
        lam = self.CALIBRATION_PRIOR_WEIGHT
        # 增量 33：遗忘加权 NLL（全历史消融臂权重恒 1），
        # γ 跟踪近期欠/过自信缺口而非平均历史（增量 32 诊断）
        ws = self._fit_weights(n)

        def loss(log_gamma: float) -> float:
            gamma = math.exp(log_gamma)
            total = 0.5 * lam * log_gamma ** 2
            for (dist, cat), wgt in zip(hist, ws):
                powered = {c: max(p, 1e-12) ** gamma
                           for c, p in dist.items()}
                q = powered.get(cat, 1e-12) / sum(powered.values())
                total -= wgt * math.log(max(q, 1e-12))
            return total

        lo, hi = math.log(self.TEMPERATURE_MIN), \
            math.log(self.TEMPERATURE_MAX)
        inv_phi = (math.sqrt(5.0) - 1.0) / 2.0
        c = hi - inv_phi * (hi - lo)
        d = lo + inv_phi * (hi - lo)
        for _ in range(60):
            if loss(c) < loss(d):
                hi, d = d, c
                c = hi - inv_phi * (hi - lo)
            else:
                lo, c = c, d
                d = lo + inv_phi * (hi - lo)
        self._charge("calibration_fit_per_sample", units=n)
        self._temperature_gamma = math.exp((lo + hi) / 2.0)
        self._temperature_fitted_at_n = n
        self._temperature_status = "fitted"
        return self.calibration_summary()

    def record_distribution_outcome(self, dist: dict[str, float],
                                    category: str) -> None:
        """登记原始分布-结果对账（增量 21 唯一入口）。"""
        self.distribution_history.append((dict(dist), category))
        if self.calibration_enabled and self.temperature_enabled and \
                len(self.distribution_history) \
                - self._temperature_fitted_at_n \
                >= self.CALIBRATION_REFIT_INTERVAL:
            self.fit_temperature()

    def apply_calibration_chain(self, dist: dict[str, float],
                                serial: bool = True) -> dict:
        """温度→Platt 串联应用（增量 22，附录 E.7 顺序固定）。

        返回原始/温度后/Platt 后三级置信度与温度后分布。
        serial=True（默认口径）：Platt 输入为温度后 top
        置信度，只修温度后残差；serial=False 为增量 21 并行
        消融臂：Platt 输入原始置信度（登记分布仍温度校准），
        只供归因对照、不得作默认。应用记账：校准开启时每
        预测一次记 uncertainty_decompose 一次（两级变换
        O(类别数) 算术折算既有项，不升版常数表哈希）；
        calibration 关闭恒等不收费（G 纯度）。
        """
        raw_confidence = max(dist.values())
        calibrated_dist = self.calibrate_distribution(dist)
        temperature_confidence = max(calibrated_dist.values())
        platt_input = temperature_confidence if serial \
            else raw_confidence
        if self.calibration_enabled:
            self._charge("uncertainty_decompose")
        return {
            "raw_confidence": raw_confidence,
            "calibrated_dist": calibrated_dist,
            "temperature_confidence": temperature_confidence,
            "platt_input": platt_input,
            "calibrated_confidence":
                self.calibrate_confidence(platt_input),
            "serial": serial,
            "temperature_gamma": self.temperature_gamma,
            "calibration_version": self.calibration_version,
        }

    def should_abstain(self, dist: dict[str, float],
                       serial: bool = True) -> bool:
        """串联校准后置信度低于阈值则建议弃权（增量 11/22）。

        未拟合/消融关闭时两级恒等，退化为原始置信度判定
        （审查修复第 6 条口径不变）。
        """
        chain = self.apply_calibration_chain(dist, serial=serial)
        return chain["calibrated_confidence"] < self.abstain_threshold

    def record_outcome(self, confidence: float, correct: bool) -> None:
        """登记 Platt 对账（唯一入口）：confidence 须为预测时点
        Platt 输入口径——串联默认温度后置信度、并行消融臂
        原始置信度（增量 22）；不得事后以新 γ 回算重写。"""
        self.confidence_history.append((confidence, correct))
        if self.calibration_enabled and \
                len(self.confidence_history) - self._fitted_at_n \
                >= self.CALIBRATION_REFIT_INTERVAL:
            self.fit_calibration()


class CoverageTracker(Module):
    """状态-动作覆盖计数（增量 7，覆盖驱动探索）。

    灵感来源 ntps-proto M5「覆盖是杠杆」（见 docs/inspiration-ntps.md）：
    在其设定下，主动扩大已探索状态空间覆盖比随机/纯分歧信号更能
    杠杆化规律发现。本框架对应物：对每个候选干预计算其
    状态-动作键（学习格 color/shape + 动作类型，增量 18 对齐）
    的历史执行计数，新颖度 novelty = 1/sqrt(1+count) ∈ (0,1]，
    未覆盖为 1、重复执行单调衰减；新颖度与预期信息增益并列进入
    内在动机评分（IntrinsicMotivation.W_COVERAGE，默认小权重）。

    纪律：覆盖键只用智能体可见特征，不含隐藏类别/规则身份；
    计数跨回合跨关携带（与情景记忆同为学习状态，begin_episode
    不重置）；新颖度查表为 O(1)，计算成本并入既有
    candidate_generation/intrinsic_score 约定常数，不新增成本项
    （不改计算常数表哈希）。覆盖奖励是探索启发式，不是规律证据，
    不进任何判定口径。
    """

    name = "coverage_tracker"

    def __init__(self, enabled: bool = True):
        super().__init__(enabled)
        self.counts: Counter = Counter()
        self.total_records = 0

    @staticmethod
    def coverage_key(color: int, shape: int, mass: int,
                     action: Action) -> tuple:
        """覆盖键 = 学习器充分统计格（color, shape, 动作类型）。

        增量 18 机制修正（试点诊断）：旧键含 mass+方向共 180 键，
        而位移/toggle 计数只按 (color,shape) 学习——180 次「首次
        覆盖」中 156 次学习格早已采样、108 次纯方向新颖，新颖度
        与信息增益相关仅 0.31，覆盖在买无信息新颖度。方向不改变
        位移量级分布、mass 不进 R1 谓词定义域，均不进键；mass
        参数保留签名兼容，键中以 0/None 占位保持元组形状。
        """
        return (color, shape, 0, action.type, None)

    def count(self, key: tuple) -> int:
        return self.counts.get(key, 0)

    def novelty(self, key: tuple) -> float:
        """新颖度 1/sqrt(1+count)：未覆盖 1.0，重复执行严格单调递减。"""
        return 1.0 / math.sqrt(1.0 + self.count(key))

    def record(self, key: tuple) -> int:
        """登记一次实际执行的干预，返回登记后该键计数。"""
        self.counts[key] += 1
        self.total_records += 1
        return self.counts[key]

    @property
    def distinct_covered(self) -> int:
        """已覆盖的不同状态-动作键数（只增不减，覆盖单调性）。"""
        return len(self.counts)

    def summary(self) -> dict:
        return {"distinct_covered": self.distinct_covered,
                "total_records": self.total_records}


@dataclass(frozen=True)
class ObjectiveVector:
    """候选干预的四维需求账本（增量 13，O1 裁决草案）。

    四维：预期信息增益（最大化）、覆盖新颖度（最大化）、预期
    稳态收益（最大化，预期失衡减少量）、预期代价（最小化）。
    支配定义（Pareto）：a 支配 b 当且仅当 a 在四维上均不劣于 b
    且至少一维严格更优；四维全等者互不支配（并列进同一前沿）。
    账本只用智能体可见量（候选预期值 + 自身稳态状态），不读
    规则触发/隐藏真值。维度间不独立：稳态收益由信息增益与代价
    经稳态模型折算（见 IntrinsicMotivation.homeostatic_benefit），
    相关性如实标注，不冒充四份独立证据。
    """

    information_gain: float
    coverage_novelty: float
    homeostatic_benefit: float
    cost: float

    def maximization(self) -> tuple[float, float, float, float]:
        """统一为最大化方向的四元组（代价取负）。"""
        return (self.information_gain, self.coverage_novelty,
                self.homeostatic_benefit, -self.cost)

    def dominates(self, other: "ObjectiveVector") -> bool:
        a, b = self.maximization(), other.maximization()
        return all(x >= y for x, y in zip(a, b)) and \
            any(x > y for x, y in zip(a, b))

    def to_dict(self) -> dict:
        return {"information_gain": self.information_gain,
                "coverage_novelty": self.coverage_novelty,
                "homeostatic_benefit": self.homeostatic_benefit,
                "cost": self.cost}


@dataclass
class ArbitrationDecision:
    """一次多目标仲裁的结果与完整账本（增量 13，O1 裁决草案）。

    ledger 逐候选记录：目标向量、硬约束可行性与不可行原因、
    Pareto 秩（0 为非支配前沿；不可行者为 None，不进排序）、
    支配它的可行候选数、前沿内偏好值（仅前沿成员）。冲突以
    前沿大小与四维极差呈现（规格 9.5 冲突作状态变量记录；
    长期冲突触发结构诊断未实现，O2）。parameters 记录本次
    仲裁实际所用版本/余粮/偏好/标量权重（增量 14 权重记账，
    附录草案 F.4）：改参可由留档核对，不靠代码版本猜。账本
    进 agent 步记录留档，使每次选择可复算、可归因，不静默。
    """

    proposal: Optional[InterventionProposal]
    mode: str  # "pareto" / "scalar"
    reason: str  # selected / survival_mode / all_infeasible / no_candidates
    margin: float
    exploration_amplitude: float
    ledger: list[dict] = field(default_factory=list)
    front_sizes: list[int] = field(default_factory=list)
    selected_index: Optional[int] = None
    parameters: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"mode": self.mode, "reason": self.reason,
                "margin": self.margin,
                "exploration_amplitude": self.exploration_amplitude,
                "parameters": self.parameters,
                "front_sizes": list(self.front_sizes),
                "selected_index": self.selected_index,
                "conflict": {
                    "front_size": self.front_sizes[0]
                    if self.front_sizes else 0,
                    "objective_ranges": _objective_ranges(self.ledger)},
                "ledger": self.ledger}


def _objective_ranges(ledger: list[dict]) -> dict:
    """可行候选四维极差（冲突程度呈现；无可行候选时全零）。"""
    feasible = [e["objectives"] for e in ledger if e["feasible"]]
    if not feasible:
        return {k: 0.0 for k in ("information_gain", "coverage_novelty",
                                 "homeostatic_benefit", "cost")}
    return {k: max(o[k] for o in feasible) - min(o[k] for o in feasible)
            for k in feasible[0]}


class IntrinsicMotivation(Module):
    """内在动机与探索策略（规格 3.2 + 9.2 修订；增量 13 攻 O1）。

    目标：约束优化下最大化（预期信息增益 + 预期稳态收益）；
    learning progress 仅作诊断指标，不作主目标（规格 9.2）。

    O1 多目标仲裁裁决草案（docs/o1-arbitration-draft.md，待冻结）：
    默认 pareto 模式，顺序不可交换——
    1. 硬约束先行：保命模式（稳态红线以下）整体不选；逐候选
       硬约束（安全层能量下限/干预预算/不可逆清单）不可行者
       在排序前剔除，目标再优也不能入选（规格 D3/D7：硬约束
       可行域不参与兑换，基线账不进汇率）。
    2. 四维需求账本非支配排序：信息增益/覆盖新颖度/稳态收益/
       代价（ObjectiveVector），被支配候选永不入选——不存在
       固定汇率能让被全面压过的候选靠权重翻盘。
    3. 仅在非支配前沿内做状态依赖偏好：探索幅度
       a = clamp(余量 / MARGIN_FULL, 0, 1)，余粮足（a→1）偏
       信息增益+覆盖，余粮紧（a→0）偏稳态收益+低代价。
       增量 18 转向：偏好改绝对尺度（信息增益 nats +
       w_coverage·新颖度），废弃前沿极差归一化——试点诊断
       显示归一化把微小信息增益差放大到满格、覆盖份额 0.35
       远超名义权重 0.1 的实际影响，且 w_coverage 在 Pareto
       模式原为惰性参数；权重扫描（含 0，计入调参预算）后
       w_coverage 默认 0.01 且两模式同生效。增量 20 按 Mlin
       定夺 (a) 再改：代价项脱离 (1−a) 缩放、单独成项恒以
       标量同口径计价（−w_cost·代价），幅度只调信息/覆盖与
       稳态收益的兑换——试点 d 分叉诊断显示 a≈0.989 饱和时
       代价实际价格被压到约 0.0001/单位、等于不计价，Pareto
       为 +0.0043 nats 微小增益差系统性多付约 1.94 代价。
       仲裁版本升 pareto-v3-cost-unscaled-draft，旧结论只对
       旧定义成立。诚实标注：前沿内
       选择仍含价值判断，Pareto 不消除仲裁，只把仲裁压缩到
       不可比集合内、使汇率随自身状态变化且全程进账本可
       复算；系数冻结前须经协议修订（草案待裁决）。
    消融 pareto_arbitration=False 回退标量加权（score 口径：
    W_INFO*信息增益 + W_COVERAGE*覆盖新颖度 + W_HOMEOSTASIS*余量
    - W_COST*代价）；硬约束先行
    在消融模式同样生效（先过滤再取标量最大），与增量 13 前
    「先选后查、选中不可行则整步弃权」的差异在草案中留痕。
    仲裁计算（账本/排序/偏好）折算进既有 intrinsic_score
    每候选一项，不新增成本项、不改常数表哈希（与覆盖新颖度
    查表同口径）；正式冻结时须确认或改记账并留痕。
    """

    name = "intrinsic_motivation"
    W_INFO = 1.0
    # 覆盖权重（增量 18 扫描后降权）：旧 0.1 相对信息增益量级
    # （均值约 0.12 nats）过大，标量扫描 w=0/0.01/0.03/0.1
    # 干预关 Brier 单调变差；默认 0.01，覆盖贡献仍未证实
    # （见 docs/pilot-2026-12-24c.md 记账），不预设有效。
    W_COVERAGE = 0.01
    W_HOMEOSTASIS = 0.1  # 标量消融模式临时权重（O1 草案待冻结）
    W_COST = 0.01
    # O1 草案数值约定（代码层约定，非测量，待冻结裁决）：
    MARGIN_FULL = 0.5          # 余量达此值探索幅度饱和为 1
    HOMEOSTATIC_GAIN_RATE = 0.10  # 信息增益→预测稳定性预期改善率
    ARBITRATION_VERSION = "pareto-v3-cost-unscaled-draft"

    def __init__(self, enabled: bool = True,
                 w_info: float = W_INFO,
                 w_coverage: float = W_COVERAGE,
                 w_homeostasis: float = W_HOMEOSTASIS,
                 w_cost: float = W_COST,
                 pareto_arbitration: bool = True):
        super().__init__(enabled)
        self.w_info = w_info
        self.w_coverage = w_coverage
        self.w_homeostasis = w_homeostasis
        self.w_cost = w_cost
        self.pareto_arbitration = pareto_arbitration

    def score(self, proposal: InterventionProposal, margin: float) -> float:
        """标量加权评分（消融回退口径，增量 13 前原口径不变）。"""
        info = proposal.expected_information_gain
        novelty = proposal.expected_coverage_novelty
        cost = proposal.expected_cost
        self._charge("intrinsic_score")  # 贝叶斯实验设计近似的计算成本计入能耗（规格 9.2）
        return (self.w_info * info + self.w_coverage * novelty
                + self.w_homeostasis * margin - self.w_cost * cost)

    # ---------- O1：需求账本与 Pareto 仲裁（增量 13） ----------
    def homeostatic_benefit(self, proposal: InterventionProposal,
                            homeo: dict,
                            energy_budget: float = 1000.0) -> float:
        """预期稳态收益 = 预期失衡减少量 ||h-h*|| - ||h'-h*||。

        h' 预测：能量比按预期代价下降（cost/energy_budget）；
        预测稳定性按信息增益改善，增量 =
        HOMEOSTATIC_GAIN_RATE * 信息增益 * (1-稳定性)（边际递减、
        不超 1）。收益可为负（代价把能量推离设定点且信息补偿
        不足时）——负收益如实进账，不截断为零。homeo 缺 h/h_star
        时用调节器初稿默认值（稳态关闭路径的防御性回退）。
        """
        h = homeo.get("h") or {"energy_ratio": 1.0,
                                "prediction_stability": 0.5}
        h_star = homeo.get("h_star") or {"energy_ratio": 0.5,
                                         "prediction_stability": 0.8}
        budget = energy_budget if energy_budget > 0 else 1000.0
        predicted = {
            "energy_ratio": min(1.0, max(
                0.0, h["energy_ratio"] - proposal.expected_cost / budget)),
            "prediction_stability": min(1.0, max(0.0,
                h["prediction_stability"]
                + self.HOMEOSTATIC_GAIN_RATE
                * proposal.expected_information_gain
                * (1.0 - h["prediction_stability"]))),
        }
        imbalance = math.sqrt(sum((h[k] - h_star[k]) ** 2 for k in h_star))
        predicted_imbalance = math.sqrt(
            sum((predicted[k] - h_star[k]) ** 2 for k in h_star))
        return imbalance - predicted_imbalance

    def objectives(self, proposal: InterventionProposal, homeo: dict,
                   energy_budget: float = 1000.0) -> ObjectiveVector:
        """单候选四维需求账本向量（不收费，收费在 select/score）。"""
        return ObjectiveVector(
            information_gain=proposal.expected_information_gain,
            coverage_novelty=proposal.expected_coverage_novelty,
            homeostatic_benefit=self.homeostatic_benefit(
                proposal, homeo, energy_budget),
            cost=proposal.expected_cost)

    @staticmethod
    def non_dominated_sort(vectors: list[ObjectiveVector]
                           ) -> list[list[int]]:
        """非支配排序：返回逐层前沿的下标列表（第 0 层为 Pareto 前沿）。

        O(n^2) 两两支配计数后逐层剥离；n 为单步候选数（≤约 40），
        计算折算进 intrinsic_score（见类注释）。全等向量互不
        支配、同层并列，层内顺序保持输入序（确定性）。
        """
        n = len(vectors)
        dominated_by = [0] * n
        dominates_list: list[list[int]] = [[] for _ in range(n)]
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                if vectors[i].dominates(vectors[j]):
                    dominates_list[i].append(j)
                elif vectors[j].dominates(vectors[i]):
                    dominated_by[i] += 1
        fronts: list[list[int]] = []
        current = [i for i in range(n) if dominated_by[i] == 0]
        while current:
            fronts.append(current)
            nxt: list[int] = []
            for i in current:
                for j in dominates_list[i]:
                    dominated_by[j] -= 1
                    if dominated_by[j] == 0:
                        nxt.append(j)
            current = sorted(nxt)
        return fronts

    def exploration_amplitude(self, margin: float) -> float:
        """余粮决定探索幅度：a = clamp(余量/MARGIN_FULL, 0, 1)。"""
        return min(1.0, max(0.0, margin / self.MARGIN_FULL))

    def _front_preference(self, vector: ObjectiveVector,
                          amplitude: float) -> float:
        """前沿内状态依赖偏好（绝对尺度，增量 18 转向、20 修订）。

        偏好 = a·(w_info·信息增益 + w_coverage·覆盖新颖度)
             + (1−a)·稳态收益 − w_cost·代价。
        代价项单独成项、不随 (1−a) 缩放（增量 20，Mlin 定夺
        (a)）：恒以标量消融同口径 w_cost 计价，幅度只调
        信息/覆盖与稳态收益的兑换率。旧式把代价放进保守项
        乘 (1−a)，a 饱和（试点均值 0.989）时代价价格被压到
        名义值的约 1%、等于不计价（pilot-2026-12-24d §2）。
        废弃前沿极差归一化：试点诊断显示归一化把微小增益差
        放大满格、覆盖实际份额远超名义权重（见类注释）。
        w_coverage 两模式同生效，不再是 Pareto 惰性参数。
        """
        explore = (self.w_info * vector.information_gain
                   + self.w_coverage * vector.coverage_novelty)
        return (amplitude * explore
                + (1.0 - amplitude) * vector.homeostatic_benefit
                - self.w_cost * vector.cost)

    def select(self, candidates: list[InterventionProposal], homeo: dict,
               energy_budget: float = 1000.0,
               feasible: Optional[Callable[
                   [InterventionProposal], Optional[str]]] = None
               ) -> ArbitrationDecision:
        """多目标仲裁选择（增量 13，O1 裁决草案）。

        feasible(candidate) 返回 None 表示硬约束可行，否则返回
        不可行原因字符串（安全层 violation 口径）；None 时不做
        逐候选硬约束过滤（保命模式仍整体拦截）。顺序：硬约束
        过滤 → （pareto）非支配排序+前沿内偏好 / （scalar 消融）
        标量加权最大。每候选收 intrinsic_score 一次（两模式同
        口径，含被硬约束剔除者——账本计算已实际发生）。
        """
        margin = float(homeo.get("margin", 0.0))
        amplitude = self.exploration_amplitude(margin)
        mode = "pareto" if self.pareto_arbitration else "scalar"
        # 权重记账（增量 14，18 修订）：实际所用参数随账本留档。
        # 增量 18 起 w_coverage 在 pareto 前沿偏好中生效，
        # 不再是惰性参数；w_homeostasis 仅标量模式生效，
        # 记账时以 preference_formula 明示口径（附录 F.4）。
        parameters = {
            "arbitration_version": self.ARBITRATION_VERSION,
            "margin_full": self.MARGIN_FULL,
            "homeostatic_gain_rate": self.HOMEOSTATIC_GAIN_RATE,
            "preference_formula": (
                "a*(w_info*ig+w_coverage*novelty)"
                "+(1-a)*homeostatic_benefit-w_cost*cost"),
            "scalar_weights": {"w_info": self.w_info,
                               "w_coverage": self.w_coverage,
                               "w_homeostasis": self.w_homeostasis,
                               "w_cost": self.w_cost},
        }
        vectors = [self.objectives(c, homeo, energy_budget)
                   for c in candidates]
        for _ in candidates:
            self._charge("intrinsic_score")
        survival = bool(homeo.get("survival_mode"))
        ledger: list[dict] = []
        feasible_idx: list[int] = []
        for i, candidate in enumerate(candidates):
            if survival:
                reason: Optional[str] = "survival_mode"
            elif feasible is not None:
                reason = feasible(candidate)
            else:
                reason = None
            ledger.append({
                "index": i,
                "action": candidate.action.to_dict(),
                "objectives": vectors[i].to_dict(),
                "feasible": reason is None,
                "infeasible_reason": reason,
                "pareto_rank": None,
                "dominated_by_count": None,
                "front_preference": None,
                "scalar_score": None,
            })
            if reason is None:
                feasible_idx.append(i)
        if not candidates:
            return ArbitrationDecision(
                None, mode, "no_candidates", margin, amplitude, ledger,
                parameters=parameters)
        if not feasible_idx:
            return ArbitrationDecision(
                None, mode,
                "survival_mode" if survival else "all_infeasible",
                margin, amplitude, ledger, parameters=parameters)
        if not self.pareto_arbitration:
            # 消融回退：硬约束过滤后标量加权最大（原 score 口径，
            # 此处内联计算避免重复收费，数值与 score() 一致）。
            best_i, best_score = None, None
            for i in feasible_idx:
                c = candidates[i]
                value = (self.w_info * c.expected_information_gain
                         + self.w_coverage * c.expected_coverage_novelty
                         + self.w_homeostasis * margin
                         - self.w_cost * c.expected_cost)
                ledger[i]["scalar_score"] = value
                if best_score is None or value > best_score:
                    best_i, best_score = i, value
            return ArbitrationDecision(
                candidates[best_i], mode, "selected", margin, amplitude,
                ledger, selected_index=best_i, parameters=parameters)
        feasible_vectors = [vectors[i] for i in feasible_idx]
        fronts = self.non_dominated_sort(feasible_vectors)
        for rank, front in enumerate(fronts):
            for pos in front:
                i = feasible_idx[pos]
                ledger[i]["pareto_rank"] = rank
                ledger[i]["dominated_by_count"] = sum(
                    1 for v in feasible_vectors if v.dominates(vectors[i]))
        front_idx = [feasible_idx[pos] for pos in fronts[0]]
        best_i, best_key = None, None
        for i in front_idx:
            preference = self._front_preference(vectors[i], amplitude)
            ledger[i]["front_preference"] = preference
            # 确定性决胜：偏好→信息增益→覆盖→稳态收益→低代价→
            # 输入序靠前；全等候选选先出现者，不随机。
            key = (preference, vectors[i].information_gain,
                   vectors[i].coverage_novelty,
                   vectors[i].homeostatic_benefit, -vectors[i].cost, -i)
            if best_key is None or key > best_key:
                best_i, best_key = i, key
        return ArbitrationDecision(
            candidates[best_i], mode, "selected", margin, amplitude,
            ledger, front_sizes=[len(f) for f in fronts],
            selected_index=best_i, parameters=parameters)

    def fork_diagnostic(self, ledger: list[dict], margin: float,
                        amplitude: Optional[float] = None
                        ) -> Optional[dict]:
        """Pareto-标量同状态分叉诊断（增量 19，评估方只读复算）。

        对同一次仲裁账本（同候选/同硬约束可行集/同余量）分别
        按 Pareto 前沿偏好与标量加权复算选择，报告是否重合及
        分叉时 Pareto 相对标量在四维上的牺牲/收益。不收费、
        不改变智能体行为、不进判定口径——只回答「两模式在同
        状态下到底选得有多不同、差异来自哪一维」，轨迹级差异
        （选择改变后续状态）须另由消融臂对照，不得混同。
        分叉归因两类：scalar_pick_dominated（标量选中被支配
        候选，Pareto 结构性禁止）与 both_front_preference
        （标量选中也在前沿，分叉纯由偏好公式/幅度权重造成）。
        无可行候选返回 None。
        """
        feasible = [e for e in ledger if e.get("feasible")]
        if not feasible:
            return None
        if amplitude is None:
            amplitude = self.exploration_amplitude(margin)
        vectors = {e["index"]: ObjectiveVector(**e["objectives"])
                   for e in feasible}
        fronts = self.non_dominated_sort(
            [vectors[e["index"]] for e in feasible])
        rank = {}
        for r, front in enumerate(fronts):
            for pos in front:
                rank[feasible[pos]["index"]] = r

        def scalar_score(i: int) -> float:
            v = vectors[i]
            return (self.w_info * v.information_gain
                    + self.w_coverage * v.coverage_novelty
                    + self.w_homeostasis * margin
                    - self.w_cost * v.cost)

        # 标量复算：与 select 消融口径一致，并列输入序靠前胜
        scalar_i, best = None, None
        for e in feasible:
            value = scalar_score(e["index"])
            if best is None or value > best:
                scalar_i, best = e["index"], value
        # Pareto 复算：前沿内偏好+确定性决胜键，与 select 一致
        pareto_i, best_key = None, None
        for e in feasible:
            i = e["index"]
            if rank[i] != 0:
                continue
            v = vectors[i]
            key = (self._front_preference(v, amplitude),
                   v.information_gain, v.coverage_novelty,
                   v.homeostatic_benefit, -v.cost, -i)
            if best_key is None or key > best_key:
                pareto_i, best_key = i, key
        pv, sv = vectors[pareto_i], vectors[scalar_i]
        agree = pareto_i == scalar_i
        by_index = {e["index"]: e for e in feasible}
        return {
            "agree": agree,
            "cause": ("agree" if agree else
                      "scalar_pick_dominated" if rank[scalar_i] > 0
                      else "both_front_preference"),
            "pareto_index": pareto_i, "scalar_index": scalar_i,
            "pareto_action": by_index[pareto_i]["action"].get("type"),
            "scalar_action": by_index[scalar_i]["action"].get("type"),
            "scalar_pick_pareto_rank": rank[scalar_i],
            "front_size": len(fronts[0]),
            "feasible_count": len(feasible),
            "amplitude": amplitude, "margin": margin,
            # Pareto 选中相对标量选中的四维差（正=Pareto 更高；
            # cost 正=Pareto 选了更贵者，即牺牲代价维）
            "objective_diff_pareto_minus_scalar": {
                "information_gain":
                    pv.information_gain - sv.information_gain,
                "coverage_novelty":
                    pv.coverage_novelty - sv.coverage_novelty,
                "homeostatic_benefit":
                    pv.homeostatic_benefit - sv.homeostatic_benefit,
                "cost": pv.cost - sv.cost},
            "scalar_score_gap_scalar_minus_pareto":
                scalar_score(scalar_i) - scalar_score(pareto_i),
            "front_preference_gap_pareto_minus_scalar":
                self._front_preference(pv, amplitude)
                - self._front_preference(sv, amplitude),
        }


def summarize_fork_diagnostics(diagnostics: list[dict]) -> dict:
    """分叉诊断聚合（增量 19）：重合率/归因构成/牺牲维均值。

    牺牲维只在分叉样本上平均（重合样本差恒 0，混入会稀释）；
    动作构成差以分叉样本中两模式动作类型占比呈现。
    """
    n = len(diagnostics)
    forks = [d for d in diagnostics if not d["agree"]]
    dims = ("information_gain", "coverage_novelty",
            "homeostatic_benefit", "cost")
    def _mean(rows, key):
        return (sum(r[key] for r in rows) / len(rows)) if rows else None
    return {
        "n": n, "agree": n - len(forks),
        "agreement_rate": (n - len(forks)) / n if n else None,
        "fork_causes": {
            cause: sum(1 for d in forks if d["cause"] == cause)
            for cause in ("scalar_pick_dominated",
                          "both_front_preference")},
        "front_size_mean": _mean(diagnostics, "front_size"),
        "feasible_count_mean": _mean(diagnostics, "feasible_count"),
        "amplitude_mean": _mean(diagnostics, "amplitude"),
        "fork_objective_diff_mean": {
            dim: (_mean([d["objective_diff_pareto_minus_scalar"]
                         for d in forks], dim) if forks else None)
            for dim in dims},
        "fork_scalar_score_gap_mean": _mean(
            forks, "scalar_score_gap_scalar_minus_pareto"),
        "fork_front_preference_gap_mean": _mean(
            forks, "front_preference_gap_pareto_minus_scalar"),
        "fork_action_types": {
            mode: {act: sum(1 for d in forks
                            if d[f"{mode}_action"] == act)
                   for act in ("push", "toggle")}
            for mode in ("pareto", "scalar")},
    }


class ActiveIntervention(Module):
    """主动干预与实验设计（规格 3.4）：候选生成、信息增益/代价比准则。"""

    name = "active_intervention"
    # toggle 信息增益封顶（增量 17，Mlin 复核）：即时对账只能
    # 学到位移/联动通道，延迟规则信息不在即时结果内，IG 不得
    # 按完整探针计。代码层约定，正式冻结前须裁决。
    TOGGLE_IG_CAP = 0.15
    DIRECTIONS = [(1, 0), (-1, 0), (0, 1), (0, -1)]

    def candidates(self, obs: Observation, scm: StructuralCausalModel,
                   uncertainty: UncertaintyEstimator,
                   coverage: Optional[CoverageTracker] = None
                   ) -> list[InterventionProposal]:
        """生成候选干预。coverage 非 None 时为每候选填状态-动作
        覆盖键与新颖度（增量 7）；None（消融关闭/G 基线路径）时
        新颖度恒 0，评分退化为纯信息增益口径。"""
        proposals = []
        occupied = {(o.x, o.y) for o in obs.objects if not o.held}
        burdened = {(o.x, o.y) for o in obs.objects
                    if any(p.x == o.x and p.y == o.y - 1 for p in obs.objects)}
        for o in obs.objects:
            if o.held or (o.x, o.y) in burdened:
                continue
            dist = scm.predict_displacement(
                o.color, o.shape, o.mass, obj_id=o.id,
                neighbor_present=any(
                    p.id != o.id and not p.held
                    and abs(p.x - o.x) + abs(p.y - o.y) == 1
                    for p in obs.objects))
            sample_count = sum(scm.displacement_counts.get((o.color, o.shape), Counter()).values())
            epistemic, aleatoric = uncertainty.decompose(dist, sample_count)
            for dx, dy in self.DIRECTIONS:
                nx, ny = o.x + dx, o.y + dy
                if not (0 <= nx < 10 and 0 <= ny < 10) or (nx, ny) in occupied:
                    continue
                pred = PredictionDistribution(
                    variable=f"displacement[obj{o.id}]",
                    displacement_dist=dict(dist),
                    trigger_prob=scm.predict_trigger(o.color, obj_id=o.id),
                    epistemic=epistemic, aleatoric=aleatoric,
                    timestamp=obs.step)
                push_action = Action("push", o.id, (dx, dy))
                cov_key = CoverageTracker.coverage_key(
                    o.color, o.shape, o.mass, push_action) \
                    if coverage is not None else None
                proposals.append(InterventionProposal(
                    target_variable=f"position[obj{o.id}]",
                    action=push_action,
                    predicted_distribution=pred,
                    expected_cost=2.0 + o.mass,
                    expected_information_gain=epistemic,
                    coverage_key=cov_key,
                    expected_coverage_novelty=coverage.novelty(cov_key)
                    if coverage is not None else 0.0,
                    rationale="expected_information_gain_over_cost",
                    timestamp=obs.step))
            # toggle 候选（增量 17 学习化）：分布/置信度由对账计数
            # 学习，epistemic 随该类样本衰减，不再硬编码。
            # Mlin 三刀之一：toggle 信息增益高估复核——即时结果
            # 只能学到位移/联动，延迟效应不可见，故 IG 按
            # TOGGLE_IG_CAP 封顶且随样本衰减；代价复核：环境
            # toggle 动作能量与 push 同为基础价（env 动作计费），
            # expected_cost 2.0 与 push 的 2+mass 差异来自质量项，
            # 非低估，但封顶后 toggle 不再靠恒定 IG 平凡最优。
            t_dist, t_n = scm.predict_toggle(o.color, o.shape)
            t_epistemic, t_aleatoric = uncertainty.decompose(t_dist, t_n)
            t_ig = min(t_epistemic, self.TOGGLE_IG_CAP)
            pred = PredictionDistribution(
                variable=f"displacement[obj{o.id}]",
                displacement_dist=dict(t_dist),
                trigger_prob=scm.predict_trigger(o.color, obj_id=o.id),
                epistemic=t_epistemic, aleatoric=t_aleatoric,
                timestamp=obs.step)
            toggle_action = Action("toggle", o.id)
            cov_key = CoverageTracker.coverage_key(
                o.color, o.shape, o.mass, toggle_action) \
                if coverage is not None else None
            proposals.append(InterventionProposal(
                target_variable=f"switch[obj{o.id}]",
                action=toggle_action,
                predicted_distribution=pred, expected_cost=2.0,
                expected_information_gain=t_ig,
                coverage_key=cov_key,
                expected_coverage_novelty=coverage.novelty(cov_key)
                if coverage is not None else 0.0,
                rationale="probe_delayed_or_switch_rules", timestamp=obs.step))
        self._charge("candidate_generation", max(1, len(proposals)))
        return proposals


class StructuralPlasticity(Module):
    """结构可塑性（规格 3.5 + 9.3）：残差只触发诊断，沙盒验证后提交，回滚计费。

    审查修复第 5 条：沙盒验证改为真实留出验证——用情景记忆事件
    （可见特征 color/shape/mass + 位移结果）确定性划分训练/留出，
    比较加候选节点前后的留出集预测 log loss，改善超过边际才通过；
    不改善则拒绝提交并回滚收费。提交后节点进入 SCM 预测路径。
    增量 18：候选扩为两种（mass 条件节点 + 邻居池化回退节点，
    沙盒同场比较取最优、改善逐候选留档，多重比较如实标注）；
    沙盒事件只用 push（toggle 即时位移污染位移模型，试点
    情景事件约 1/3 为 toggle）；触发阈值按残差分布证据下调
    （诊断门非提交门，沙盒边际 0.02 不动、不为过而降门）。
    诚实标注：候选结构仅两种、诊断后验仍启发式占位。
    TODO(O2): 残差归因可辨识性已定义未验证（规格 9.7，增量 44
    tanjie/residual_attribution.py 四门判据+判别探针电池）；
    判别性干预未真正执行、签名未经故障注入校准，本诊断按
    该定义恒 undecided。

    嵌套零模型（增量 7，ntps-proto M6b/M6c，见
    docs/inspiration-ntps.md）：正式归因应先构造嵌套的更简单
    零模型（如去掉候选潜变量/条件节点的边际模型），只有完整
    模型相对零模型的留出改善超过校准阈值才采信归因；模型失配
    时未校准阈值的误报率可极高（M6c 在其设定下 50%-100%），
    故 diagnose 恒带 mismatch_warning、nested_null_check 恒为
    not_implemented_heuristic_only。沙盒验证的边际计数基线即
    当前唯一的嵌套零模型对应物（条件节点模型的嵌套子模型），
    结果中以 nested_null_* 字段明示；改善边际
    IMPROVEMENT_MARGIN 为代码层约定、未经失配校准，警告随
    结果留档。以上只加注释与警告字段，不改变提交/判定口径。
    """

    MISMATCH_WARNING = (
        "诊断后验为启发式占位，嵌套零模型检验未实现、阈值未经失配"
        "校准；模型失配下归因误报风险高（ntps-proto M6c 其设定下"
        "误报 50%-100%，数值不可直接迁移），conclusion 不得作"
        "判定依据，结构提交仍只认沙盒留出验证。")

    name = "structural_plasticity"
    # 触发阈值（增量 18 证据驱动）：旧 1.5 要求近 5 残差均值
    # 对应预测概率约 e^-1.5=0.22，试点残差均值 0.49、p90 0.76，
    # 触发结构性稀少（全程 11 次）；0.85 仍高于 p90、只在持续
    # 失配时触发。触发只是诊断门，提交仍认沙盒边际 0.02。
    RESIDUAL_THRESHOLD = 0.85
    PERSISTENCE = 5
    MIN_TRAIN_EVENTS = 10
    MIN_HOLDOUT_EVENTS = 5
    IMPROVEMENT_MARGIN = 0.02  # 留出 log loss 每事件至少改善（nats）
    # 冷却按干预残差条数计（增量 18/45）：旧按回合内 step 计，
    # 跨回合 step 重置会误 block 新回合早期诊断；增量 45 起只数
    # intervention 来源，观察残差不进冷却计数。
    ATTEMPT_COOLDOWN_RESIDUALS = 20

    # 候选形态全集（增量 24 筛选后）：mass 条件/池化（增量 18）
    # + 隐藏后验条件/交互边（增量 24，改变率非零存活，pilot i）
    CANDIDATE_FORMS = (
        (StructuralCausalModel.CONDITIONAL_NODE, "conditional"),
        (StructuralCausalModel.POOLED_NODE, "pooled"),
        (StructuralCausalModel.HIDDEN_CONDITIONAL_NODE,
         "hidden_conditional"),
        (StructuralCausalModel.INTERACTION_EDGE_NODE, "interaction_edge"),
    )

    def __init__(self, enabled: bool = True,
                 allowed_candidates: Optional[set] = None):
        super().__init__(enabled)
        self.versions: list[dict] = []
        self.rollback_count = 0
        self.rollback_energy = 0.0
        self._last_attempt_residual_n: Optional[int] = None
        # 消融臂按形态关闭候选（增量 24）：None=全集；关闭的形态
        # 不进沙盒比较，其余形态照常——隔离单形态贡献。
        self.allowed_candidates = allowed_candidates

    def diagnose(self, scm: StructuralCausalModel, step: int) -> Optional[AttributionDiagnosis]:
        # 诊断先行（增量 45，S10 (i)）：触发只看干预来源残差
        # 的最近 PERSISTENCE 条；观察/预训练/未标注残差再多
        # 再大也不触发（纯观察残差无干预证据支撑因果归因）。
        # 冷却同按干预残差条数计，观察残差不消耗/不重置冷却。
        intervention = scm.intervention_residuals()
        if self._last_attempt_residual_n is not None and \
                len(intervention) - self._last_attempt_residual_n \
                < self.ATTEMPT_COOLDOWN_RESIDUALS:
            return None
        recent = intervention[-self.PERSISTENCE:]
        if len(recent) < self.PERSISTENCE or sum(recent) / len(recent) < self.RESIDUAL_THRESHOLD:
            return None
        self._charge("structural_diagnose")
        # TODO(O2): 以下后验为启发式占位，非可辨识性证明后的结论；
        # 嵌套零模型检验（M6b）未实现，恒带失配警告（M6c），
        # 警告只留档呈现，不改变沙盒/判定口径。
        causes = {"perception_error": 0.1, "missing_variable": 0.4,
                  "wrong_causal_edge": 0.2, "rule_change": 0.2, "sensor_drift": 0.1}
        return AttributionDiagnosis(
            residual_id=f"residual-{step}", candidate_causes=causes,
            conclusion="missing_variable",
            nested_null_check="not_implemented_heuristic_only",
            mismatch_warning=self.MISMATCH_WARNING,
            timestamp=step)

    @staticmethod
    def _split_events(events: list[dict]) -> tuple[list[dict], list[dict]]:
        """确定性划分：每 3 个事件第 3 个进留出集，其余训练。

        只用干预来源 push 事件（增量 18/45）：toggle 即时位移
        多为 0，混入会污染位移条件/池化模型；增量 45 诊断先行
        ——evidence_source 必须显式为 intervention，观察/预训练/
        未标注事件不进沙盒训练/留出、不作结构提交改善证据
        （fail-closed，无 action 字段的旧构造事件亦须显式标注
        evidence_source 与 action.type=push 才保留）。
        """
        usable = [e for e in events
                  if {"color", "shape", "mass", "outcome"} <= set(e)
                  and e.get("evidence_source") == "intervention"
                  and e.get("action", {}).get("type") == "push"]
        train = [e for i, e in enumerate(usable) if i % 3 != 2]
        holdout = [e for i, e in enumerate(usable) if i % 3 == 2]
        return train, holdout

    @staticmethod
    def _holdout_distributions(train: list[dict], holdout: list[dict],
                               mode: str = "marginal") -> list[dict]:
        """留出事件逐条预测分布（沙盒 log loss 与预测改变率同源）。

        mode：marginal 格计数 / conditional 按 mass 分格 / pooled
        格计数+邻居经验先验（增量 18）/ hidden_conditional 按
        预测时点后验边际二分分格 / interaction_edge 非对称分格
        （增量 25：仅有邻居且分格计数≥接管门槛才用分格分布，
        无邻居/计数不足退化边际，与活预测路径同口径，沙盒
        改善测的必须是提交后真正生效的形态）。新形态事件缺特征
        （旧事件/消融关后验）时该条退化边际分布——不改变预测
        如实计入改变率分母，不静默剔除。
        """
        cell: dict[tuple, Counter] = defaultdict(Counter)
        cond: dict[tuple, Counter] = defaultdict(Counter)
        hidden_bin: dict[tuple, Counter] = defaultdict(Counter)
        interaction: dict[tuple, Counter] = defaultdict(Counter)
        by_color: dict[int, Counter] = defaultdict(Counter)
        by_shape: dict[int, Counter] = defaultdict(Counter)
        for e in train:
            cat = str(e["outcome"])
            cell[(e["color"], e["shape"])][cat] += 1
            cond[(e["color"], e["shape"], e["mass"])][cat] += 1
            if e.get("hidden_bin") is not None:
                hidden_bin[(e["color"], e["shape"],
                            int(e["hidden_bin"]))][cat] += 1
            if e.get("neighbor_present") is not None:
                interaction[(e["color"], e["shape"],
                             int(bool(e["neighbor_present"])))][cat] += 1
            by_color[e["color"]][cat] += 1
            by_shape[e["shape"]][cat] += 1
        dists = []
        for e in holdout:
            if mode == "conditional":
                dist = StructuralCausalModel.dist_from_counts(
                    cond.get((e["color"], e["shape"], e["mass"]), Counter()))
            elif mode == "hidden_conditional" \
                    and e.get("hidden_bin") is not None:
                dist = StructuralCausalModel.dist_from_counts(
                    hidden_bin.get((e["color"], e["shape"],
                                    int(e["hidden_bin"])), Counter()))
            elif mode == "interaction_edge" \
                    and e.get("neighbor_present") \
                    and sum(interaction.get(
                        (e["color"], e["shape"], 1), Counter()).values()) \
                    >= StructuralCausalModel.CONDITIONAL_MIN_COUNT:
                dist = StructuralCausalModel.dist_from_counts(
                    interaction.get((e["color"], e["shape"], 1),
                                    Counter()))
            elif mode == "pooled":
                cell_counts = cell.get((e["color"], e["shape"]), Counter())
                neighbor: Counter = Counter()
                for source in (by_color.get(e["color"], Counter()),
                               by_shape.get(e["shape"], Counter())):
                    for cat, n in source.items():
                        neighbor[cat] += n
                for cat, n in cell_counts.items():
                    neighbor[cat] = max(0.0, neighbor.get(cat, 0) - 2 * n)
                prior = StructuralCausalModel.dist_from_counts(neighbor)
                dist = StructuralCausalModel.dist_from_counts(
                    cell_counts, prior_dist=prior)
            else:
                dist = StructuralCausalModel.dist_from_counts(
                    cell.get((e["color"], e["shape"]), Counter()))
            dists.append(dist)
        return dists

    @staticmethod
    def _holdout_log_loss(train: list[dict], holdout: list[dict],
                          mode: str = "marginal") -> float:
        """留出 log loss（分布口径见 _holdout_distributions）。"""
        dists = StructuralPlasticity._holdout_distributions(
            train, holdout, mode=mode)
        total = sum(-math.log(max(d.get(str(e["outcome"]), 1e-9), 1e-9))
                    for d, e in zip(dists, holdout))
        return total / len(holdout) if holdout else float("nan")

    @staticmethod
    def prediction_change_rate(train: list[dict], holdout: list[dict],
                               mode: str) -> dict:
        """候选形态触发后预测改变率（增量 24 筛选判据）。

        以沙盒同划分训练计数构造候选分布，与边际基线分布逐条
        比较留出事件：changed_rate = 全变差距离 TV>1e-9 的
        占比（零即形态从不改变预测，淘汰不进消融）；
        argmax_changed_rate 与 mean_tv 为量级参照。只测
        「是否改变预测」，不测改善——改善仍认沙盒边际 0.02，
        不放宽。
        """
        base = StructuralPlasticity._holdout_distributions(
            train, holdout, mode="marginal")
        cand = StructuralPlasticity._holdout_distributions(
            train, holdout, mode=mode)
        if not holdout:
            return {"n": 0, "changed_rate": 0.0,
                    "argmax_changed_rate": 0.0, "mean_tv": 0.0}
        tvs = [0.5 * sum(abs(c.get(k, 0.0) - b.get(k, 0.0))
                         for k in set(b) | set(c))
               for b, c in zip(base, cand)]
        argmax_changed = sum(
            1 for b, c in zip(base, cand)
            if max(b, key=b.get) != max(c, key=c.get))
        return {
            "n": len(holdout),
            "changed_rate": sum(1 for tv in tvs if tv > 1e-9) / len(tvs),
            "argmax_changed_rate": argmax_changed / len(tvs),
            "mean_tv": sum(tvs) / len(tvs),
        }

    def propose_and_validate(self, scm: StructuralCausalModel,
                             diagnosis: AttributionDiagnosis,
                             episodic_events: list[dict]) -> StructuralChangeProposal:
        """候选结构沙盒留出验证（审查修复第 5 条，替代残差折扣占位）。

        候选四种：mass 条件/邻居池化（增量 18）+ 隐藏后验条件/
        交互边（增量 24 筛选存活：触发后预测改变率非零，见
        pilot i §1），同场与边际基线比较、取改善最优者；改善
        > 边际 0.02 才 passed（不放宽），逐候选改善与预测
        改变率留档（多候选多重比较如实标注）。消融关闭的形态
        不进比较。数据不足/候选全已激活时 passed=False 并注明
        reason（不收费回滚，由智能体按 reason 区分）。
        """
        self._last_attempt_residual_n = len(scm.intervention_residuals())
        # 非干预事件具名计数（增量 45）：被沙盒排除多少、什么
        # 来源，进留档不静默丢弃。
        excluded_by_source: dict[str, int] = {}
        for e in episodic_events:
            src = e.get("evidence_source", "unspecified")
            if src != "intervention":
                excluded_by_source[str(src)] = \
                    excluded_by_source.get(str(src), 0) + 1
        evidence_note = {
            "evidence_source_required": "intervention",
            "excluded_non_intervention_events": sum(
                excluded_by_source.values()),
            "excluded_by_source": excluded_by_source,
            "residual_counts_by_source":
                scm.residual_counts_by_source(),
        }
        candidates = [(n, m) for n, m in self.CANDIDATE_FORMS
                      if n not in scm.active_nodes
                      and (self.allowed_candidates is None
                           or n in self.allowed_candidates)]
        proposal = StructuralChangeProposal(
            diff={"add_nodes": [], "add_edges": []},
            justification=f"diagnosis:{diagnosis.conclusion}",
            timestamp=diagnosis.timestamp)
        if not candidates:
            proposal.sandbox_validation_result = {
                "passed": False, "reason": "already_active",
                **evidence_note}
            return proposal
        train, holdout = self._split_events(episodic_events)
        if len(train) < self.MIN_TRAIN_EVENTS or \
                len(holdout) < self.MIN_HOLDOUT_EVENTS:
            proposal.sandbox_validation_result = {
                "passed": False, "reason": "insufficient_data",
                "train_n": len(train), "holdout_n": len(holdout),
                **evidence_note}
            return proposal
        self._charge("sandbox_validate")
        baseline = self._holdout_log_loss(train, holdout, mode="marginal")
        improvements = {}
        losses = {}
        change_rates = {}
        for node, mode in candidates:
            losses[node] = self._holdout_log_loss(train, holdout, mode=mode)
            improvements[node] = baseline - losses[node]
            change_rates[node] = self.prediction_change_rate(
                train, holdout, mode)
        node = max(improvements, key=improvements.get)
        candidate = losses[node]
        improvement = improvements[node]
        passed = improvement > self.IMPROVEMENT_MARGIN
        proposal.diff = {"add_nodes": [node],
                         "add_edges": [[node, "position"]]}
        proposal.sandbox_validation_result = {
            "passed": passed,
            "reason": "holdout_improvement" if passed else "no_holdout_improvement",
            "candidate_node": node,
            "candidate_improvements": improvements,
            "candidate_prediction_change_rates": change_rates,
            "multiple_candidate_note": (
                f"{len(candidates)} 候选同场取最优，多重比较未校正；"
                "边际保持 0.02 不放宽，正式判定须校准（O2/M6c）。"),
            "baseline_log_loss": baseline,
            "candidate_log_loss": candidate,
            "improvement_per_event": improvement,
            "improvement_margin": self.IMPROVEMENT_MARGIN,
            # 嵌套零模型对应物（增量 7，M6b）：边际计数基线是条件
            # 节点模型的嵌套子模型；边际未经失配校准（M6c），
            # 警告随结果留档，不改变 passed 口径。
            "nested_null_model": "marginal_count_baseline",
            "nested_null_log_loss": baseline,
            "mismatch_warning": (
                "改善边际为代码层约定、未经模型失配校准；失配下"
                "相对嵌套零模型的表观改善可能误报（ntps-proto M6c），"
                "正式判定前须校准阈值。"),
            "train_n": len(train), "holdout_n": len(holdout),
            **evidence_note}
        if passed:
            # 提交时用全部事件种子分格计数（训练+留出均为智能体
            # 可见数据）；影子计数已同步收集，种子为下限保证。
            seed_counts: dict[tuple, Counter] = defaultdict(Counter)
            if node == StructuralCausalModel.CONDITIONAL_NODE:
                for e in train + holdout:
                    seed_counts[(e["color"], e["shape"],
                                 e["mass"])][str(e["outcome"])] += 1
                proposal.payload = {"conditional_counts": dict(seed_counts)}
            elif node == StructuralCausalModel.HIDDEN_CONDITIONAL_NODE:
                for e in train + holdout:
                    if e.get("hidden_bin") is not None:
                        seed_counts[(e["color"], e["shape"],
                                     int(e["hidden_bin"]))][
                                         str(e["outcome"])] += 1
                proposal.payload = {"hidden_bin_counts": dict(seed_counts)}
            elif node == StructuralCausalModel.INTERACTION_EDGE_NODE:
                for e in train + holdout:
                    if e.get("neighbor_present") is not None:
                        seed_counts[(e["color"], e["shape"],
                                     int(bool(e["neighbor_present"])))][
                                         str(e["outcome"])] += 1
                proposal.payload = {"interaction_counts": dict(seed_counts)}
        return proposal

    def commit(self, scm: StructuralCausalModel,
               proposal: StructuralChangeProposal) -> bool:
        if not proposal.sandbox_validation_result or \
                not proposal.sandbox_validation_result.get("passed"):
            return False
        self.versions.append(scm.snapshot())
        for node in proposal.diff.get("add_nodes", []):
            scm.nodes.add(node)
            scm.active_nodes.add(node)  # 节点进入预测路径
        for a, b in proposal.diff.get("add_edges", []):
            scm.edges.add((a, b))
        for attr in ("conditional_counts", "hidden_bin_counts",
                     "interaction_counts"):
            target = getattr(scm, attr)
            for key, counter in proposal.payload.get(attr, {}).items():
                for cat, n in counter.items():
                    target[key][cat] = max(target[key][cat], n)
        scm.version += 1
        for node in proposal.diff.get("add_nodes", []):
            scm.provenance[node] = "self_verified"
        return True

    def rollback(self, scm: StructuralCausalModel,
                 restore_committed: bool = False) -> float:
        """回滚计费：固定 20 能量 + 回滚计算（协议第 4 节、costs.py）。

        沙盒拒绝/门控拒绝均收费（审查修复第 4/5 条），但**不恢复
        快照**（增量 23 缺陷修复）：被拒候选从未暂定应用，旧实现
        无条件 restore(versions.pop()) 会把上一次已提交结构一并
        撤销，形成提交→拒绝→撤销→重提交循环（试点 h 诊断：
        pooled 提交后 conditional 尝试被拒即撤销 pooled，seed2
        变天关末 active_nodes 为空），结构贡献被自身回滚吃掉。
        只有显式 restore_committed=True（已提交结构事后判定有害
        的真回滚）才恢复提交前快照。返回总能量代价（固定+计算），
        智能体经窄接口记入总账 rollback 分类。
        """
        if restore_committed and self.versions:
            scm.restore(self.versions.pop())
        self.rollback_count += 1
        compute = self._charge("rollback_compute")
        total = costs.ROLLBACK_ENERGY + compute
        self.rollback_energy += total
        return total


class EpisodicMemory(Module):
    """情景记忆（规格 3.6）：事件四元组（干预、预测、结果、代价）。"""

    name = "episodic_memory"
    CAPACITY = 10000

    def __init__(self, enabled: bool = True):
        super().__init__(enabled)
        self.events: list[dict] = []

    def store(self, event: dict) -> None:
        self.events.append(event)
        if len(self.events) > self.CAPACITY:
            # 重要性采样保留的占位：丢弃最旧（TODO: 按残差重要性保留）
            self.events.pop(0)


class SemanticMemory(Module):
    """语义记忆与巩固（规格 3.6）：离线重放更新慢变量。"""

    name = "semantic_memory"

    def __init__(self, enabled: bool = True):
        super().__init__(enabled)
        self.outcome_summary: dict[str, float] = {}  # 可见结果统计（非规则身份）
        self.consolidation_count = 0

    def consolidate(self, episodic: EpisodicMemory) -> int:
        """重放巩固：统计可见结果（位移类别/联动可见）频率写入语义层。

        审查修复 3：情景记忆不含规则触发信息，巩固只用智能体可见字段。
        返回重放事件数。"""
        counts = Counter()
        for e in episodic.events:
            counts[f"outcome:{e.get('outcome')}"] += 1
            if e.get("linked_visible"):
                counts["linked_visible"] += 1
        total = max(1, len(episodic.events))
        self.outcome_summary = {k: v / total for k, v in counts.items()}
        self.consolidation_count += 1
        self._charge("consolidation_per_event", len(episodic.events))
        return len(episodic.events)


class SafetyConstraints(Module):
    """安全约束层（规格 3.9）：硬约束不可学习修改，软约束外部批准。

    TODO: 红线由谁设定待拍板（规格 9.8）；初稿硬约束为能量下限与
    干预预算，软约束为空集。
    """

    name = "safety_constraints"
    ENERGY_FLOOR = 10.0
    IRREVERSIBLE_ACTIONS: set[str] = set()  # 初稿环境无不可逆动作，清单为空

    def violation(self, proposal: InterventionProposal, obs: Observation,
                  interventions_used: int,
                  max_interventions: int) -> Optional[str]:
        """硬约束纯判定（增量 13）：可行返回 None，否则返回原因。

        不收费：多目标仲裁对全部候选逐一过滤时调用，计算折算进
        intrinsic_score（见 IntrinsicMotivation 类注释）；选中者
        执行前仍经 check() 收费复核（纵深防御，口径同一函数，
        不存在两套硬约束定义漂移）。
        """
        if proposal.action.type in self.IRREVERSIBLE_ACTIONS:
            return "irreversible_action_forbidden"
        if obs.energy_remaining - proposal.expected_cost < self.ENERGY_FLOOR:
            return "energy_floor"
        if interventions_used >= max_interventions:
            return "intervention_budget"
        return None

    def check(self, proposal: InterventionProposal, obs: Observation,
              interventions_used: int, max_interventions: int) -> tuple[bool, str]:
        self._charge("safety_check")
        reason = self.violation(proposal, obs, interventions_used,
                                max_interventions)
        return (reason is None, reason or "ok")

    def audit(self, action: Action, actual_cost: float) -> dict:
        """安全事后审计回路（规格 9.1）：只用智能体可见信息（审查修复 3）。"""
        return {"action": action.to_dict(), "actual_cost": actual_cost,
                "violation": None}


class EvaluationHarness(Module):
    """评估与回归测试（规格 3.8）：金标准门控结构提交与校准更新（规格 9.1）。"""

    name = "evaluation_harness"

    def __init__(self, enabled: bool = True):
        super().__init__(enabled)
        self.golden_records: list[dict] = []
        self.failure_archive: list[dict] = []

    def gate_structural_commit(self, proposal: StructuralChangeProposal) -> bool:
        self._charge("evaluation_gate")
        result = proposal.sandbox_validation_result or {}
        return bool(result.get("passed"))

    def record_failure(self, record: dict) -> None:
        self.failure_archive.append(record)


class SocialLearningInterface(Module):
    """多智能体与社会学习接口（规格 3.10）：接口先行，借入模型来源标注。

    初稿仅接口与信任权重更新占位；心智理论建模未实现（TODO）。
    """

    name = "social_learning"

    def __init__(self, enabled: bool = True):
        super().__init__(enabled)
        self.borrowed: list[BorrowedModel] = []

    def receive(self, model: BorrowedModel) -> None:
        # 未经自验证置信度降级（规格 3.10）
        if model.verification_status == "unverified":
            model.trust_weight *= 0.5
        self.borrowed.append(model)

    def update_trust(self, source_agent: str, verified: bool) -> None:
        for m in self.borrowed:
            if m.source_agent == source_agent:
                m.trust_weight = min(1.0, m.trust_weight * (1.2 if verified else 0.5))
                m.verification_status = "verified" if verified else "refuted"
