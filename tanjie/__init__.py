"""《探界》(Tanjie) 人工智能框架代码初稿。

依据：技术规格 v2 与最小实验协议 v1（2026-12-23）。
纯 Python 标准库实现。占位与未实现项见 README。
"""
from .agent import SystemConfig, TanjieAgent
from .bf01 import (BF01Result, SeedEffectSummary, joint_verdict,
                   seed_effect_summary)
from .bf01 import bayes_factor_01 as bf01_bayes_factor
from .env import AgentInterface, GridWorldEnv, make_agent_interface
from .modules import ArbitrationDecision, CoverageTracker, ObjectiveVector
from .runner import run_episode, run_experiment, write_artifacts
from .stats import (hierarchical_paired_analysis, paired_systems_bootstrap,
                    power_table, recommend_scale, simulate_power,
                    stratified_paired_analysis)
from .systems import SYSTEMS, build_agent

__all__ = ["GridWorldEnv", "AgentInterface", "make_agent_interface",
           "TanjieAgent", "SystemConfig", "SYSTEMS",
           "build_agent", "run_episode", "run_experiment", "write_artifacts",
           "hierarchical_paired_analysis", "paired_systems_bootstrap",
           "simulate_power", "power_table",
           "recommend_scale", "stratified_paired_analysis",
           "SeedEffectSummary", "BF01Result", "seed_effect_summary",
           "bf01_bayes_factor", "joint_verdict", "CoverageTracker",
           "ObjectiveVector", "ArbitrationDecision"]
__version__ = "0.1.0-draft"
