# 06 代码导览

> **要点**：纯 Python 标准库（≥3.10）、无第三方依赖。先跑测试确认环境，再跑冒烟看八系统同题运行，最后用判定脚本读归档。冒烟数值只证明管线通，不证明框架对。

## 1. 目录结构

```mermaid
flowchart TD
  ROOT["creek-ai 仓库"]
  ROOT --> PKG["tanjie/ 内部实现包"]
  ROOT --> ALIAS["creek_ai/ 品牌别名包<br/>与 tanjie 等价、子模块同一对象"]
  ROOT --> TESTS["tests/ 单元与 stated case 测试"]
  ROOT --> DOCS["docs/ 规格/协议/草案/本导览"]
  ROOT --> GOLDEN["golden/ 金标准场景集（评估方资产）"]
  ROOT --> ART["artifacts/ 冒烟留档 JSON"]
  ROOT --> ENTRY["run_smoke.py 冒烟入口<br/>decision.py 判定入口<br/>freeze-manifest.json 冻结哈希"]
  PKG --> ENV["env.py 环境/窄接口/审计"]
  PKG --> MOD["modules.py 十模块"]
  PKG --> AGT["agent.py 组装/学习循环"]
  PKG --> SYS["systems.py 八系统配置"]
  PKG --> RUN["runner.py 四关运行器"]
  PKG --> STAT["metrics.py / stats.py / bf01.py<br/>指标与统计判定"]
  PKG --> MISC["rules.py / types.py / costs.py<br/>sealed.py / golden.py"]
```

| 路径 | 内容 | 对应协议/规格 |
|---|---|---|
| `tanjie/env.py` | 网格环境、噪声、代价、预算强制、预测登记、窄接口、评估方审计 | 协议 1、4 节 |
| `tanjie/rules.py` | 规则家族 R1–R7、采样、难度、变天变更、多样性协变量 | 协议 2 节 |
| `tanjie/modules.py` | 十模块接口与骨架（见 [02](02-architecture.md)） | 规格 3 节 |
| `tanjie/agent.py` | `SystemConfig` 开关、智能体组装、学习循环状态机 | 规格 2.2、协议 3 节 |
| `tanjie/systems.py` | 八系统 A/B-vis/B-oracle/C/D/E/F/G 配置 | 协议 3 节 |
| `tanjie/runner.py` | 四关实验运行、同题种子、留档工件 | 协议 5、8 节 |
| `tanjie/metrics.py` | 六维指标与判定函数 | 协议 6、7 节 |
| `tanjie/stats.py` | 分层模型、功效模拟、协变量分层、配对 bootstrap | 协议 11.2 |
| `tanjie/bf01.py` | BF01 与 TOST 冲突矩阵 | 协议 7、10.4 |
| `tanjie/costs.py` | 计算能耗约定常数表（版本+哈希） | 协议 4.1 |
| `tanjie/types.py` | 接口契约数据结构 | 规格 10.2 |
| `tanjie/sealed.py` | 封存集独立保管方接口占位（不实现内容，访问抛错） | 协议 10.1 |
| `tanjie/golden.py` + `golden/` | 金标准场景集加载与门控（70 场景） | 规格 3.8 |
| `creek_ai/__init__.py` | 别名包：`import creek_ai` ≡ `import tanjie` | 改名追溯（原名 Tanjie 保留） |
| `decision.py` | 六维判定/证伪/消融/冻结清单独立入口 | 协议 7 节 |
| `run_smoke.py` | 八系统冒烟入口 | — |

## 2. 快速开始

```bash
# 全部测试（在仓库根目录）
python3 -m unittest discover -s tests -v

# 八系统冒烟（默认每关 2 回合、200 步/回合，工件写入 artifacts/）
python3 run_smoke.py --episodes 2

# 对归档做六维判定
python3 decision.py artifacts/

# 核验冻结哈希清单
python3 decision.py --verify-manifest
```

| 命令 | 看什么 | 注意 |
|---|---|---|
| 单元测试 | 环境确定性、规则、指标手算、消融开关、防泄漏、校准、仲裁决胜等 stated case | 全过只说明实现符合自述用例，不是泛化证据 |
| 冒烟 | 八系统同题跑通四关、变天暴露率、能量总账、留档 JSON | 默认步数 200 与协议一致（变天时点 80–120 可达）；缩小回合数即非正式规模 |
| 判定 | 六维判定、证伪冲突矩阵、消融、缺失维度明示 `not_available` | 缺失不静默补零 |
| 哈希核验 | 协议/环境/指标/判定脚本/金标准 manifest 哈希 | `sealed_combo_hash` 为 null 明示未登记（前置未关闭） |

正式规模参数已在代码默认值中（四关各 30 回合、12 主种子口径见协议 v1.2、B-vis 预训练 10000 样本），但**正式仿真未获准开跑**：封存保管方前置未关闭，且须先报规模确认。不要把冒烟输出当正式结果引用。

## 3. 测试地图（按主题找 stated case）

| 测试文件 | 钉住什么 |
|---|---|
| `test_rules.py` | 七类规则各 ≥5 用例、冲突优先级、难度采样 |
| `test_env.py` | 确定性、代价、预算强制、预测登记不可改、被压/支撑语义 |
| `test_metrics.py` | 指标手算样例、TOST/Brier/ECE |
| `test_systems.py` | 八系统冒烟与消融开关、同题指纹 |
| `test_review_fixes.py` / `test_review_fixes2.py` | 审查修复 stated case：配对同题、变天暴露、信息泄漏、接口收窄、计量、沙盒 |
| `test_coverage_exploration.py` | 覆盖新颖度、诊断失配警告 |
| `test_hidden_posterior.py` | 隐藏后验集中/无信号不虚假集中、枚举记账、防泄漏 |
| `test_calibration.py` | Platt 校准、冷启动、弃权联动、记账、防泄漏 |
| `test_pareto_arbitration.py` | 支配/硬约束优先/余量幅度/消融/决胜确定性/权重记账 |
| `test_stats.py` / `test_bf01.py` / `test_decision.py` | 分层模型、功效、BF01、判定脚本 |
| `test_golden.py` | 金标准 70 场景期望与归因门控 |
| `test_diversity_covariate.py` | 规则类型多样性协变量进分析 |
| `test_creek_ai_alias.py` | 别名包与原包等价 |

## 4. 读代码的推荐顺序

```mermaid
flowchart LR
  A["systems.py<br/>八系统差异一目了然"] --> B["agent.py<br/>学习循环主线"]
  B --> C["modules.py<br/>按需跳读单模块"]
  C --> D["env.py<br/>窄接口与字段拆分"]
  D --> E["runner.py + metrics.py<br/>四关与六维"]
  E --> F["decision.py + stats.py<br/>判定链"]
```

1. 先 `systems.py`（几十行）：理解对照/消融如何仅靠开关实现。
2. 再 `agent.py` 的 `SystemConfig` 与学习循环：看预测登记、仲裁、弃权、结构尝试的顺序纪律。
3. `modules.py` 按 [02](02-architecture.md) 的表跳读；每个类 docstring 标注规格出处与 TODO。
4. `env.py` 重点看 `AgentInterface` 与 `StepFeedback`/`AuditRecord` 拆分——信息隔离是硬纪律。
5. 最后判定链：`runner.py` 留档格式 → `decision.py` 六维判定 → `stats.py` 分层模型假设。

## 5. 改代码前须知

| 纪律 | 说明 |
|---|---|
| 不实现封存内容 | 不写封存规则形式、不访问封存集；`sealed.py` 只保留保管方接口 |
| 不静默 | 新增计算操作先登记进 `costs.py` 常数表；未知操作报错不计零；降级/截断必须明示 |
| 常数变更走冻结 | 改常数表/阈值/权重须协议修订整表重新冻结，未冻结前标注代码层约定 |
| 基线纯度 | 给 C 加新机制时，确认 G/E 等基线是否应关闭该机制并写明理由 |
| 防泄漏 | 智能体路径不得引用评估方字段（`rule_firings`/`audit_log`/隐藏真值）；新路径补防泄漏测试 |
| 消融先行 | 新机制带 `SystemConfig` 开关，贡献以消融判定，不预设有效 |
| 冒烟不作结论 | 任何数值汇报注明冒烟/内部验证层级 |

> **要点**：这个仓库最值得学的工程习惯是「每个主张都有 stated case 测试、每个占位都有 TODO 出处、每个数值都有证据层级标注」。改任何一处时，请保持这三件事。

回到 [导览首页](README.md)；权威规范见 [`../tech-spec-v2.md`](../tech-spec-v2.md) 与 [`../protocol-v1.2-draft.md`](../protocol-v1.2-draft.md)。
