# 02 十模块架构与数据流

> **要点**：系统由十个模块组成，模块间只通过带来源标注的数据结构通信；三条回路（内感受、安全审计、评估门控）是规格 v2 修订时补上的，缺了它们归因会混入自身状态、代价无人对账、退化结构能上岗。

## 1. 架构图

```mermaid
flowchart TD
  BODY["身体状态/内感受"] -->|"能量/完整性/传感器健康"| PER["感知编码与状态估计"]
  ENV["环境 GridWorldEnv"] -->|"观测 o_t"| PER
  PER -->|"潜状态 z_t"| SCM["结构因果模型 SCM"]
  SCM --> UNC["不确定性估计与校准"]
  HOM["稳态调节器"] -.->|"硬约束/余量"| EXP["内在动机与探索策略"]
  UNC -->|"可约不确定性"| EXP
  EXP -->|"候选干预"| SAFE["安全约束层"]
  SAFE -->|"批准动作"| ENV
  ENV -->|"结果/实际代价"| AUDIT["安全事后审计"]
  AUDIT --> SAFE
  AUDIT --> EPI["情景记忆"]
  EPI -->|"重放巩固"| SEM["语义记忆"]
  SEM --> SCM
  SCM -->|"持续残差"| DIAG["归因诊断/判别性干预"]
  DIAG --> PLAS["结构可塑性"]
  PLAS -.->|"候选结构"| EVAL["评估与回归测试"]
  EVAL -.->|"提交门控"| SCM
  EVAL -.->|"校准参数门控"| UNC
  SOC["社会学习接口"] -->|"借入模型+来源/信任权重"| SCM
```

实线 = 数据流，虚线 = 控制流。三条回路的由来：

| 回路 | 解决什么 | 若缺失 |
|---|---|---|
| 内感受回路 | 身体状态（能量/完整性/传感器健康）作为观测进入状态估计 | 干预归因混入自身状态变化，分不清「世界变了」还是「我没电了」 |
| 安全审计回路 | 实际代价与不可逆后果事后回写安全层与情景记忆 | 预测代价与实际代价无人对账，硬约束形同虚设 |
| 评估门控回路 | 结构变更提交与校准参数更新由评估模块把关 | 退化版本直接上线，只能事后报告问题 |

## 2. 十模块职责与实现程度

实现程度如实标注：**真实骨架** = 逻辑已实现但简化；**占位** = 接口真实、内部为简单实现或未实现。

| # | 模块 | 类（`tanjie/modules.py`） | 职责 | 实现程度 |
|---|---|---|---|---|
| 1 | 稳态调节器 | `HomeostaticRegulator` | h_t、设定点 h*、红线 h_min、探索余量 B_t、保命模式 | 真实骨架；设定点先验给定（来源设计未做） |
| 2 | 内在动机与探索 | `IntrinsicMotivation` + `CoverageTracker` | 信息增益+覆盖新颖度+稳态收益的约束优化；Pareto 多目标仲裁 | 真实评分与仲裁；权重为代码层约定待冻结 |
| 3 | 结构因果模型 | `StructuralCausalModel` | 干预预测、残差、来源标注、隐藏类别后验 | 计数型学习器占位；无一般因果发现（O3） |
| 4 | 主动干预与实验设计 | `ActiveIntervention` | 候选生成、信息增益/代价比、干预前登记预测 | 真实 |
| 5 | 结构可塑性 | `StructuralPlasticity` | 诊断→沙盒留出验证→提交/回滚计费 | 诊断启发式占位（O2）；候选结构两种（mass 条件/邻居池化回退） |
| 6 | 情景/语义记忆 | `EpisodicMemory` / `SemanticMemory` | 事件四元组、重放巩固 | 真实骨架；保留策略占位 |
| 7 | 不确定性与校准 | `UncertaintyEstimator` | epistemic/aleatoric 分解、Platt 校准、弃权 | 分解为近似占位；校准真实（见 [03](03-knowledge-map.md)） |
| 8 | 评估与回归测试 | `EvaluationHarness` | 结构提交门控、失败留档 | 门控真实；金标准集在 `golden/`（评估方资产） |
| 9 | 安全约束层 | `SafetyConstraints` | 硬约束检查、事后审计 | 能量下限/预算真实；红线待定 |
| 10 | 社会学习接口 | `SocialLearningInterface` | 借入模型、来源与信任权重 | 接口占位；心智理论未实现 |

## 3. 学习循环状态机

每一步在 `tanjie/agent.py` 中逐步记录 trace：

```mermaid
stateDiagram-v2
  OBSERVE --> PREDICT
  PREDICT --> SELECT_INTERVENTION
  SELECT_INTERVENTION --> ACT: 安全约束通过
  SELECT_INTERVENTION --> ABSTAIN: 不确定性超阈且不可约
  ACT --> ATTRIBUTE
  ATTRIBUTE --> UPDATE: 参数更新
  UPDATE --> CONSOLIDATE
  UPDATE --> STRUCTURAL_CHANGE: 残差持续且诊断为缺结构
  STRUCTURAL_CHANGE --> SANDBOX_VALIDATE
  SANDBOX_VALIDATE --> COMMIT: 验证通过
  SANDBOX_VALIDATE --> ROLLBACK: 验证失败（计费）
  CONSOLIDATE --> EVALUATE
  COMMIT --> EVALUATE
  ROLLBACK --> EVALUATE
  ABSTAIN --> OBSERVE
  EVALUATE --> OBSERVE
```

关键顺序纪律（不可交换）：

1. **预测先登记、后行动**：干预前必须 `register_prediction`，登记后不可改（含时间戳与哈希）。事后改预测 = 运行无效。
2. **残差只触发诊断，不直接触发改结构**：五类残差来源（感知错误/潜变量缺失/因果边错误/规则变更/传感器漂移）不可直接辨识，须先做判别性干预。
3. **硬约束先于目标优化**：不可行候选不进排序，目标再优也不入选（Pareto 仲裁同理，见 [03](03-knowledge-map.md)）。

## 4. 接口契约与信息隔离

模块间数据结构在 `tanjie/types.py`，规格要求字段含单位、时间戳、来源标注。更重要的是**评估方信息与智能体信息严格拆分**：

```mermaid
sequenceDiagram
  participant A as 智能体（agent.py）
  participant I as 窄接口 AgentInterface
  participant E as 环境 GridWorldEnv
  participant V as 评估方（audit_log）
  A->>I: register_prediction（登记后不可改）
  A->>I: step（动作）
  I->>E: 执行 + 规则结算
  E-->>A: StepFeedback（代价/错误码/登记状态/预算违规）
  E-->>V: AuditRecord（含 rule_firings，仅评估方）
  Note over A,V: 智能体看不到规则触发/身份/隐藏类别<br/>联动只能由可见位置变化推断
```

| 隔离措施 | 机制 | 措辞限定 |
|---|---|---|
| 反馈字段拆分 | `StepFeedback` 不含规则触发/身份/截断字段；审计只在环境侧 `audit_log` | 测试以源码检查钉住（智能体代码不引用评估方字段） |
| 窄接口 | `act` 只接收 `env.AgentInterface`（登记预测/步进/计费/预算读取），不持有环境对象，无 `__dict__` | **进程内结构约束，不是安全边界**；防泄漏靠封存保管与审计，不靠此接口 |
| 金标准隔离 | `golden/` 为评估方资产，智能体代码不引用 | 校准/后验防泄漏测试覆盖新路径 |

## 5. 能量总账：一切计费

有限性不是叙事，是账本。每回合能量总账四分类，合计参与预算强制：

| 分类 | 内容 | 计量 |
|---|---|---|
| 动作 | observe/wait/push/lift/drop/toggle | 协议 1.2 代价表 |
| 计算 | 预测、评分、诊断、沙盒、枚举、校准拟合…… | `tanjie/costs.py` 约定常数表（非物理测量，哈希可核） |
| 回滚 | 结构变更验证失败 | 固定 20 + 回滚计算 1 = 21 |
| 巩固 | 情景重放 | 每事件 0.02 |

> **要点**：计算成本进总账意味着「想得越多越贵」——无代价探索等价于穷举，不产生判断力。常数表是计分约定而非测量，正式分析须附 ±50% 缩放敏感性；常数变更须协议修订整表重新冻结（当前表 v3，待随 v1.4 冻结）。

**代码对应**：模块 `tanjie/modules.py`、组装与状态机 `tanjie/agent.py`、环境与窄接口 `tanjie/env.py`、常数表 `tanjie/costs.py`、接口类型 `tanjie/types.py`。下一篇 [03-knowledge-map.md](03-knowledge-map.md) 逐项拆解用到的技术。
