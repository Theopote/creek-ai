"""《探界》(Tanjie) 人工智能框架代码初稿。

依据：技术规格 v2 与最小实验协议 v1（2026-12-23）。
纯 Python 标准库实现。占位与未实现项见 README。
"""
from .agent import SystemConfig, TanjieAgent
from .env import AgentInterface, GridWorldEnv, make_agent_interface
from .runner import run_episode, run_experiment, write_artifacts
from .systems import SYSTEMS, build_agent

__all__ = ["GridWorldEnv", "AgentInterface", "make_agent_interface",
           "TanjieAgent", "SystemConfig", "SYSTEMS",
           "build_agent", "run_episode", "run_experiment", "write_artifacts"]
__version__ = "0.1.0-draft"
