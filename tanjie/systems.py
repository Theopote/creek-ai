"""八个系统版本组装配置（协议第 3 节、10.3 B 变体、10.5 G 基线）。

差异仅在模块开关与 B 的预训练（协议第 3 节）。
"""
from __future__ import annotations

from .agent import SystemConfig, TanjieAgent

SYSTEMS: dict[str, SystemConfig] = {
    "A": SystemConfig(
        name="A", can_intervene=False,
        description="只观察版：动作限 observe/wait，下限参照（协议 10.5）"),
    "B-vis": SystemConfig(
        name="B-vis", pretrain_samples=10000, frozen_topology=True,
        structural_plasticity=False,
        description="背答案版：可见集 10000 规则集样本预训练，考试拓扑冻结（协议 10.3）"),
    "B-oracle": SystemConfig(
        name="B-oracle", can_intervene=False, placeholder=True,
        description="封存分布信息上限版，仅参照不参与胜负；初稿为占位，"
                    "不访问封存集（协议 10.3）TODO: 由独立保管方提供"),
    "C": SystemConfig(
        name="C", description="完整探界：十模块全开（协议第 3 节）"),
    "D": SystemConfig(
        name="D", can_intervene=False,
        description="去干预消融：同 A，内在动机空转计费（协议第 3 节）"),
    "E": SystemConfig(
        name="E", intrinsic_motivation=False, random_intervention=True,
        description="去内在动机消融：干预均匀随机，安全约束仍生效"),
    "F": SystemConfig(
        name="F", structural_plasticity=False, frozen_topology=True,
        description="去结构可塑性消融：拓扑冻结，仅参数更新"),
    "G": SystemConfig(
        name="G", intrinsic_motivation=False, structural_plasticity=False,
        homeostasis=False, greedy_info_gain=True, hidden_posterior=False,
        calibration=False,
        description="启发式主动学习基线：信息增益贪心、无结构可塑性、无稳态、"
                    "无隐藏后验、无频率校准（协议 10.5，增量 9/11 基线纯度）"),
}


def build_agent(system: str, seed: int = 0) -> TanjieAgent:
    if system not in SYSTEMS:
        raise ValueError(f"未知系统 {system}，可选 {sorted(SYSTEMS)}")
    return TanjieAgent(SYSTEMS[system], seed=seed)
