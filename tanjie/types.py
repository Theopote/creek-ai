"""模块间接口契约数据结构（技术规格 v2 第 10.2 节）。

所有结构带时间戳与来源标注；单位在字段名或注释中写明。
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Optional


def canonical_hash(payload: Any) -> str:
    """对可 JSON 序列化对象计算 SHA-256（规范化键序）。"""
    text = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass
class Action:
    """动作。type ∈ observe/wait/push/lift/drop/toggle/adjust_mass。

    adjust_mass（增量 43，mass 真 do 接口）：加减负重把目标物体
    质量档设为 mass_value（1–3），只改质量档；规则引擎随后按
    新质量结算（R4 区域总质量、push/lift 代价）。协议 1.2 原
    动作集无此动作，属有界段 do 接口改造，留痕于
    docs/o3-intervention-consistency.md 增量 43 节。
    """

    type: str
    obj_id: Optional[int] = None
    direction: Optional[tuple[int, int]] = None  # (dx, dy) 单位向量
    cell: Optional[tuple[int, int]] = None
    mass_value: Optional[int] = None  # adjust_mass 目标质量档 1–3

    def is_intervention(self) -> bool:
        return self.type in ("push", "lift", "drop", "toggle",
                             "adjust_mass")

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ObjectView:
    """观测中的物体可见属性（隐藏类别不可见，协议 1.1）。"""

    id: int
    x: int
    y: int
    color: int
    shape: int
    mass: int
    held: bool = False


@dataclass
class InteroceptiveState:
    """内感受状态（规格 9.1 内感受回路、10.2 契约）。能量单位为协议能量单位。"""

    timestamp: int
    energy_remaining: float
    energy_budget: float
    integrity: float = 1.0  # 结构完整性 [0,1]，初稿恒为 1，TODO: 与真实身体状态绑定
    sensor_health: list[float] = field(default_factory=lambda: [1.0])
    units: str = "energy_unit"


@dataclass
class Observation:
    timestamp: int  # 步数
    objects: list[ObjectView]
    energy_remaining: float
    step: int
    interoceptive: Optional[InteroceptiveState] = None
    sensor_id: str = "grid_symbolic"
    noise_model_id: str = "attr_replace_p0.05"
    source: str = "environment"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class PredictionDistribution:
    """结构化预测（协议 10.2）：逐物体位移类别分布 + 触发事件 + 延迟分布。"""

    variable: str
    displacement_dist: dict[str, float]  # 键为位移类别 "-2".."2"（沿动作方向格数）
    trigger_prob: float = 0.5  # 规则触发事件概率
    delay_dist: dict[str, float] = field(default_factory=lambda: {"0": 1.0})
    epistemic: float = 0.0
    aleatoric: float = 0.0
    calibration_version: str = "uncalibrated-v0"
    timestamp: int = 0
    source: str = "agent"

    def normalized(self) -> "PredictionDistribution":
        total = sum(self.displacement_dist.values())
        if total <= 0:
            raise ValueError("位移分布总和必须为正")
        self.displacement_dist = {k: v / total for k, v in self.displacement_dist.items()}
        return self

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class InterventionProposal:
    target_variable: str
    action: Action
    predicted_distribution: PredictionDistribution
    expected_cost: float
    reversibility: str = "reversible"  # reversible / irreversible
    rationale: str = ""
    expected_information_gain: float = 0.0
    # 覆盖驱动探索（增量 7，灵感来源 ntps-proto M5「覆盖是杠杆」，
    # 见 docs/inspiration-ntps.md）：状态-动作覆盖键与新颖度
    # novelty = 1/sqrt(1+count) ∈ (0,1]，未覆盖为 1。与信息增益
    # 并列进入内在动机评分，权重可配、默认小权重；消融关闭时为 0。
    coverage_key: Optional[tuple] = None
    expected_coverage_novelty: float = 0.0
    timestamp: int = 0
    source: str = "exploration_policy"


@dataclass
class AttributionDiagnosis:
    """残差归因诊断（规格 9.3：残差只触发诊断，不直接触发结构变更）。

    嵌套零模型与失配警告（增量 7，灵感来源 ntps-proto M6b/M6c，
    见 docs/inspiration-ntps.md）：归因结论在采信前应先与嵌套的
    更简单零模型比较（如「无潜变量缺失、仅边际计数」的嵌套模型），
    只有完整模型相对零模型的改善超过校准阈值才归因——ntps-proto
    M6b 用嵌套零模型防误报，M6c 显示模型失配下误报率可达
    50%-100%（其自身设定下的数值，不可直接迁移到本框架），
    故阈值必须校准、未校准的归因必须带失配警告。
    本框架当前诊断后验仍为启发式占位、嵌套零模型检验未实现，
    故 nested_null_check 恒为 not_implemented_heuristic_only 且
    mismatch_warning 必填；两字段只作留档与呈现，不改变任何
    判定口径（沙盒留出验证与协议第 7 节判定不受影响）。
    """

    residual_id: str
    candidate_causes: dict[str, float]  # 五类来源后验：感知错误/潜变量缺失/因果边错误/规则变更/传感器漂移
    discriminative_intervention: Optional[Action] = None
    conclusion: str = "undecided"
    # 嵌套零模型检验状态：not_implemented_heuristic_only（当前）/
    # passed / failed（正式实现后）；未通过前 conclusion 不得作判定依据
    nested_null_check: str = "not_implemented_heuristic_only"
    # 失配警告：模型失配下归因误报风险的明示文本，无警告时为 None
    mismatch_warning: Optional[str] = None
    timestamp: int = 0
    source: str = "structural_plasticity"


@dataclass
class StructuralChangeProposal:
    diff: dict[str, Any]  # {add_nodes, remove_nodes, add_edges, remove_edges}
    justification: str
    sandbox_validation_result: Optional[dict] = None
    rollback_plan: str = "restore_previous_version"
    cost_estimate: float = 20.0  # 回滚计费 20 能量（协议第 4 节）
    # 候选结构载荷（如沙盒训练出的条件计数种子），提交时装入 SCM；
    # diff 只放可 JSON 序列化的结构摘要，载荷不进留档 diff。
    payload: dict[str, Any] = field(default_factory=dict)
    timestamp: int = 0
    source: str = "structural_plasticity"


@dataclass
class BorrowedModel:
    """借入模型（规格 3.10）：来源标注、信任权重、验证状态。"""

    source_agent: str
    trust_weight: float
    verification_status: str = "unverified"  # unverified / verified / refuted
    provenance_chain: list[str] = field(default_factory=list)
    payload: dict[str, Any] = field(default_factory=dict)
    timestamp: int = 0


@dataclass
class StepFeedback:
    """step 返回给智能体的可见反馈（审查修复 3：与评估方审计拆分）。

    只含智能体可合法获知的信息：代价、错误码、预测登记状态、预算违规。
    不含规则触发/规则身份/截断等评估方字段；智能体路径只许读本结构。
    """

    step: int
    cost: float
    done: bool = False
    error: Optional[str] = None
    prediction_id: Optional[str] = None
    prediction_missing: bool = False
    budget_violation: Optional[str] = None
    timestamp: int = 0
    source: str = "environment"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class AuditRecord:
    """每步审计记录（协议 1.4、11.4 留档）——评估方专用。

    rule_firings/truncated_chain 是规则身份信息，只许评估方经
    env.audit_log 读取；env.step 返回给智能体的是 StepFeedback。
    """

    step: int
    action: dict
    cost: float
    cost_breakdown: dict[str, float] = field(default_factory=dict)
    rule_firings: list[str] = field(default_factory=list)
    irreversible: bool = False
    error: Optional[str] = None
    prediction_id: Optional[str] = None
    prediction_missing: bool = False
    budget_violation: Optional[str] = None
    truncated_chain: bool = False
    timestamp: int = 0
    source: str = "environment"

    def to_dict(self) -> dict:
        return asdict(self)

    def agent_view(self, done: bool = False) -> StepFeedback:
        """剥离评估方字段，生成智能体可见反馈。"""
        return StepFeedback(
            step=self.step, cost=self.cost, done=done, error=self.error,
            prediction_id=self.prediction_id,
            prediction_missing=self.prediction_missing,
            budget_violation=self.budget_violation,
            timestamp=self.timestamp)
