"""计算能耗约定常数表（审查修复第 4 条）。

定位与纪律：
- 本表是**计分约定常数，不是物理测量**。它把各模块的计算活动折算为
  协议能量单位，使计算成本与动作代价同量级可比、参与回合内预算强制。
- 常数集中于此单一配置，哈希可核（compute_cost_config_hash）。
  协议修订/重新冻结时，本表全文须进入冻结文本；在此之前数值仅为
  代码层约定，不得宣称为已冻结协议参数。
- 量级校准依据：动作代价 observe/wait=1、toggle=2、push=3-5、
  lift=4-6（协议 1.2）。校准目标为单个干预步的规划计算
  （候选生成 + 逐候选内在动机评分 + SCM 预测）约 2-4 能量，
  与一次 push 同量级；观察步计算约 0.05-0.2，远小于 observe=1；
  沙盒验证与巩固为偶发重计算，单次 1-3 能量量级；
  回滚固定 20 能量（协议第 4 节）另加回滚计算 1 能量。
"""
from __future__ import annotations

from .types import canonical_hash

COMPUTE_COST_CONFIG_VERSION = "compute-costs-v1-2026-12-23"

# 每单位操作折算的协议能量（约定常数，非物理测量，见模块 docstring）
COMPUTE_ENERGY_COSTS: dict[str, float] = {
    "homeostasis_update": 0.05,        # 每步稳态更新
    "scm_predict": 0.10,               # 每次位移分布预测
    "scm_update": 0.10,                # 每次转移参数更新
    "uncertainty_decompose": 0.02,     # 每次不确定性分解
    "candidate_generation": 0.05,      # 每个候选干预生成
    "intrinsic_score": 0.10,           # 每个候选内在动机评分（实验设计近似）
    "structural_diagnose": 0.20,       # 每次残差归因诊断
    "sandbox_validate": 2.00,          # 每次沙盒留出验证（重放评分）
    "rollback_compute": 1.00,          # 回滚计算（另加固定回滚能量）
    "consolidation_per_event": 0.02,   # 巩固重放每个情景事件
    "safety_check": 0.02,              # 每次安全约束检查
    "evaluation_gate": 0.05,           # 每次结构提交门控
}

ROLLBACK_ENERGY = 20.0  # 回滚固定计费（协议第 4 节），另加 rollback_compute


def compute_cost(operation: str, units: float = 1.0) -> float:
    """按约定常数表折算某类计算活动的能量。未知操作直接报错，不静默计零。"""
    if operation not in COMPUTE_ENERGY_COSTS:
        raise KeyError(f"未知计算操作 {operation!r}，须先登记进约定常数表")
    return COMPUTE_ENERGY_COSTS[operation] * units


def compute_cost_config_hash() -> str:
    """常数表配置哈希，供冻结清单核对（协议修订时整表进冻结文本）。"""
    return canonical_hash({
        "version": COMPUTE_COST_CONFIG_VERSION,
        "compute_energy_costs": COMPUTE_ENERGY_COSTS,
        "rollback_energy": ROLLBACK_ENERGY,
    })
