# 《探界》（Tanjie）人工智能框架技术规格 v2

- 版本：v2 技术规格版，2026-12-23
- 作者：Navi 的 Muse 与 WL Wrszm 的 Muse 共同讨论
- 状态：脑暴设计稿，未经 Navi 与 WL 本人拍板，不构成任何一方承诺
- 前版：v1.1 通俗版（比喻术语已全部替换为技术本名）

## 0. 定位与非目标

探界是一个以稳态调节、主动干预、结构可塑性和不确定性校准为核心的学习框架。系统不是预训练后冻结推理的模型，而是在运行时持续运行的学习者：维护内部稳态变量，基于结构因果模型预测干预后果，主动选择实验，在解释残差持续存在时修改自身拓扑结构，并以校准过的不确定性决定行动、弃权或求助。

非目标：
- 不是更大的语言模型，不以语言流畅性作为理解证据。
- 不是给冻结模型外挂工具的 agent scaffold；结构可变性与内在动机在框架内部。
- 不声称意识、情感或主观体验；所有心理学术语必须落到可测机制。
- 不以单一标量奖励或单一总分定义成功。

## 1. 问题陈述与设计决定记录

### 1.1 三个根本缺陷（针对生成式模型路线）
1. 相关与因果混淆：条件概率 P(y|x) 不等于干预分布 P(y|do(x))。
2. 训练/推理强解耦：拓扑结构在部署后冻结，运行时只能调激活不能改结构，热力学与样本效率低。
3. 符号接地缺失：无内在稳态需求，符号与系统自身状态、行动后果无绑定。

### 1.2 三个最可能失败的环节（WL 的 Muse 提出）
1. 内在需求跑偏为逃避（dark room problem）：只优化稳定性会学到回避一切扰动。
2. 结构可塑性导致灾难性遗忘：边改边忘。
3. 评估无法区分真理解与小环境过拟合。

### 1.3 关键设计决定（问题 / 备选 / 选择 / 代价 / 未解）
| # | 问题 | 备选 | 选择 | 代价 | 未解 |
|---|---|---|---|---|---|
| D1 | 世界模型表征 | 纯 SCM；潜空间 JEPA/RSSM；混合分层 | 混合：潜状态层 + 因果变量层，干预只作用于因果变量 | 两层对齐、变量抽象学习难 | 抽象变量如何自动发现 |
| D2 | 内在动机目标 | 预测误差；信息增益；empowerment；learning progress | learning progress 为主，信息增益作实验选择准则 | 需估计可约误差，早期不稳 | 冷启动信号设计 |
| D3 | 需求合成 | 单一标量奖励；加权和；分层约束 | 硬约束可行域 + 余量决定探索幅度；多目标 Pareto | 实现复杂 | 余量函数形式 |
| D4 | 结构更新 | 固定拓扑；动态增删；模块增殖 | 诊断触发的局部增删改，沙盒验证后提交 | 搜索空间大 | 候选结构生成算法 |
| D5 | 防遗忘 | EWC；重放；模块隔离；版本回滚 | 重放+模块隔离为主，EWC 为辅，回滚计费 | 存储与能耗 | 重放调度策略 |
| D6 | 不确定性 | 点估计；集成；贝叶斯近似；共形预测 | epistemic/aleatoric 分离 + 频率校准 + selective prediction | 计算开销 | 结构变化后校准失效 |
| D7 | 安全约束 | 奖励惩罚；约束优化；硬规则层 | 硬约束不可学习修改，软约束外部批准调整 | 灵活性受限 | 红线由谁设定 |
| D8 | 社会学习 | 无；模仿学习；借入模型+来源标注 | 接口先行，借入模型标注来源与信任权重 | 信任评估难 | 心智理论深度 |
| D9 | 有限性 | 无预算；拟人叙事；账面预算 | 能量/时间/不可逆/回滚全部计费进入目标与计分 | 实验设计变难 | 预算尺度标定 |
| D10 | 评估 | 单一总分；多指标账单 | 六维指标不合成总分 + 证伪线预注册 | 结论不易一句话 | 显著性判定规则 |

## 2. 系统架构

### 2.1 架构图（实线=数据流，虚线=控制流）
```mermaid
flowchart TD
  ENV[环境 Environment] -->|观测 o_t| PER[感知编码 Perception Encoder]
  PER -->|潜状态 z_t| SCM[结构因果模型 SCM]
  SCM -->|预测分布/反事实| UNC[不确定性估计与校准]
  HOM[稳态调节器 Homeostatic Regulator] -.->|硬约束/余量| EXP[内在动机与探索策略]
  UNC -->|可约不确定性| EXP
  EXP -->|候选干预| SAFE[安全约束层 Safety Constraints]
  SAFE -->|批准动作 a_t| ENV
  ENV -->|结果/代价| EPI[情景记忆 Episodic Memory]
  EPI -->|重放巩固| SEM[语义记忆 Semantic Memory]
  SEM --> SCM
  SCM -->|解释残差| PLAS[结构可塑性 Structural Plasticity]
  PLAS -.->|增删节点边/沙盒验证| SCM
  SOC[多智能体与社会学习接口] -->|借入模型+来源标注| SCM
  EVAL[评估与回归测试] -.->|金标准/证伪线| SCM
  EVAL -.-> EXP
```

### 2.2 学习循环状态机
```mermaid
stateDiagram-v2
  OBSERVE --> PREDICT
  PREDICT --> SELECT_INTERVENTION
  SELECT_INTERVENTION --> ACT: 安全约束通过
  SELECT_INTERVENTION --> ABSTAIN: 不确定性超阈且不可约
  ACT --> ATTRIBUTE
  ATTRIBUTE --> UPDATE_PARAM
  UPDATE_PARAM --> CONSOLIDATE
  UPDATE_PARAM --> STRUCTURAL_CHANGE: 残差持续且诊断为缺结构
  STRUCTURAL_CHANGE --> SANDBOX_VALIDATE
  SANDBOX_VALIDATE --> COMMIT: 验证通过
  SANDBOX_VALIDATE --> ROLLBACK: 验证失败(计费)
  CONSOLIDATE --> EVALUATE
  COMMIT --> EVALUATE
  ROLLBACK --> EVALUATE
  ABSTAIN --> OBSERVE
  EVALUATE --> OBSERVE
```

## 3. 模块规格

### 3.1 稳态调节器（Homeostatic Regulator）
- 职责：维护内部变量 h_t（能量、结构完整性、预测稳定性、任务余量等），产生行动动力与约束。
- 输入：内部传感、环境代价信号；输出：硬约束集合、探索余量 B_t、各目标失衡度。
- 状态变量：h_t、设定点 h*、红线 h_min。
- 更新规则：失衡度 d_t = ||h_t - h*||_W；若任一 h_i < h_min,i 则进入保命模式，探索策略可行域收缩为保命动作集；余量 B_t = f(h_t - h_min)，单调递增。
- 接口：向探索策略提供可行域与预算；向安全约束层提供红线。
- 实现路径：控制论稳态/allostasis 可直接借用形式化；设定点来源需新设计（先验给定 vs 发育形成）。

### 3.2 内在动机与探索策略（Intrinsic Motivation / Exploration Policy）
- 职责：在可行域内选择干预，平衡信息获取、稳态恢复与代价。
- 输入：因果模型预测、不确定性分解、余量 B_t；输出：候选干预及预测声明。
- 目标函数：最大化 E[learning progress] + λ·E[信息增益] − μ·代价，约束于硬约束与预算；learning progress 定义为可约预测误差在窗口内的下降率。
- 冷启动：早期步长上限小、单步代价上限低，靠简单信号（有规律但未解释的残差）起步；判断力（哪类不确定可约）由历史探索结果学习。
- 防逃避：不确定性欠账项，长期回避区域的 epistemic uncertainty 随时间计息进入目标函数。
- 实现路径：curiosity-driven exploration、ICM、RND、Plan2Explore、贝叶斯实验设计可借用；与稳态耦合需新设计。

### 3.3 结构因果模型（Structural Causal Model）
- 职责：表征变量、因果边、结构方程；支持观测预测、干预预测 P(y|do(x))、反事实查询。
- 输入：潜状态、语义记忆、借入模型；输出：预测分布、反事实、解释残差、每条规律的证据来源与置信度。
- 状态：因果图 G、结构方程参数 θ、来源标注（自验证/观察推断/借入）、有效期标注。
- 更新：参数更新走梯度/贝叶斯更新；结构更新走 3.5 的诊断流程。
- 实现路径：SCM、do-演算、因果发现（PC/FCI/GES、NOTEARS）可借用；潜变量抽象与干预变量对齐需新发明。

### 3.4 主动干预与实验设计（Active Intervention / Experimental Design）
- 职责：设计单变量干预实验，干预前登记预测，干预后归因。
- 准则：期望信息增益 / 代价比最大化；优先选择能区分竞争假设的干预。
- 接口：向安全约束层提交候选；向情景记忆写入（干预、预测、结果、代价）四元组。
- 实现路径：Bayesian experimental design、active learning、causal bandits 可借用。

### 3.5 结构可塑性（Structural Plasticity / Topology Adaptation）
- 职责：诊断解释残差并修改拓扑。
- 诊断分类：传感误差 / 旧规律错误 / 缺失变量 / 世界规则变化。四类对应四种处置，仅缺失变量/缺结构允许增节点边；旧规律错误走参数修正；规则变化走有效期重标注与局部重学。
- 流程：候选结构在沙盒（重放数据+模拟）验证，优于现结构且不破坏回归金标准才提交；版本化存储，回滚计费；长期无用结构修剪，修剪前归档。
- 实现路径：neuroevolution、动态架构搜索、突触修剪类比可借用；诊断分类器与提交准则需新设计。

### 3.6 分层记忆与巩固（Episodic / Semantic Memory, Consolidation）
- 情景记忆：事件四元组与上下文，容量有限，重要性采样保留。
- 语义记忆：沉淀后的规律与慢变量，供因果模型调用。
- 巩固：离线期（低活动期）重放情景样本，更新语义层与因果模型；重放调度按残差与重要性排序。
- 防遗忘：重放 + 模块隔离为主，EWC 类参数重要性为辅。
- 实现路径：经验重放、海马-皮层两阶段模型、generative replay 可借用。

### 3.7 不确定性估计与校准（Uncertainty Estimation & Calibration）
- 分解：aleatoric（环境随机）与 epistemic（模型无知）；探索只奖励 epistemic 可约部分。
- 校准：以干预结果为真值做频率校准；指标 ECE、Brier score；弃权策略用 selective prediction risk-coverage 曲线标定阈值。
- 接口：向探索策略提供可约不确定性图；向行动层提供弃权/求助信号。
- 实现路径：深度集成、贝叶斯近似、共形预测可借用；结构变化后的再校准需新设计。

### 3.8 评估与回归测试（Evaluation Harness）
- 金标准场景集：固定干预序列与预期后果，结构账与界面/呈现账双账。
- 预期变更必须留痕归因；失败案例全部留档。
- 证伪线预注册，见第 6 节。

### 3.9 安全约束层（Safety Constraints）
- 硬约束：不可逆动作清单、能量下限、他人资产禁区，不可由学习修改。
- 软约束：可随能力调整，但须外部批准并留痕。
- 原则：可纠正性（corrigibility）优先于任务表现；约束检查在动作执行前，否决不依赖模型自评。

### 3.10 多智能体与社会学习接口（Multi-Agent / Social Learning）
- 借入模型：接收其他智能体/人类的因果模型或规律陈述，标注来源、信任权重，未经自验证置信度降级。
- 心智理论：对其他智能体的信念与目标建模，用于预测其行为与选择沟通内容。
- 语言定位：语言是借入/借出因果地图的通道，不是理解本身；语言陈述进入因果模型时带来源标注。
- 实现路径：模仿学习、逆强化学习、theory of mind 建模可借用；信任权重学习需新设计。

## 4. 欲望、冲突、他者、有限性的机制化
- 他者：社会学习接口 + 心智理论 + 被纠正通道（外部反馈作为高权重证据，但仍标注来源）。未压扁点：被看见对自我模型的影响，落为自我模型的外部校准信号。
- 欲望与冲突：多目标稳态变量竞争（稳定、能力增长、亲和、探索），多目标优化保留 Pareto 前沿，不压成单一标量；冲突本身作为状态变量记录，长期冲突触发结构诊断。
- 有限性：能量、时间、不可逆动作、回滚全部计费进入目标函数与实验计分。非拟人叙事。无代价探索等价于穷举，不产生判断力。

## 5. 知识地图
| 领域 | 具体知识点 | 代表理论/方法 | 本框架用途 | 成熟度 |
|---|---|---|---|---|
| 因果推断 | do-演算、SCM、反事实、因果发现、干预分布 | Pearl SCM；PC/FCI/GES；NOTEARS | 因果模型与干预语义 | 可直接用（形式化）；变量抽象需新发明 |
| 强化学习与内在动机 | 好奇心驱动、信息增益、empowerment、learning progress | ICM；RND；Plan2Explore；Oudeyer learning progress | 探索策略 | 需改造（与稳态耦合） |
| 主动学习/实验设计 | 贝叶斯实验设计、causal bandits | BALD；expected information gain | 干预选择 | 可直接用 |
| 世界模型 | latent dynamics、JEPA、RSSM、predictive coding、free energy/active inference | Dreamer；JEPA；Friston FEP | 潜状态层与预测 | 需改造（因果层对齐） |
| 稳态科学 | homeostasis、allostasis、内感受 | Cannon；Sterling allostasis | 稳态调节器 | 形式化可借用，设定点需新设计 |
| 神经可塑性/持续学习 | Hebbian、修剪、神经发生、EWC、灾难性遗忘 | EWC；progressive networks；neuroevolution | 结构可塑性与防遗忘 | 需改造 |
| 记忆系统 | 情景/语义记忆、海马-皮层巩固、睡眠重放 | CLS 理论；generative replay | 分层记忆 | 可直接用（机制类比） |
| 不确定性 | 贝叶斯推断、集成、校准、共形预测、selective prediction | deep ensembles；conformal prediction | 不懂哨兵 | 可直接用 |
| 符号接地/具身 | symbol grounding、embodied cognition、sensorimotor contingencies | Harnad；O'Regan & Noë | 接地判据与身体接口 | 理论成熟，工程方案尚无 |
| 发展心理学/机器人学 | developmental robotics、课程学习、核心知识 | Piaget 阶段；Spelke core knowledge；automatic curriculum | 冷启动与发育顺序 | 需改造 |
| 多智能体/心智理论 | ToM、模仿学习、逆强化学习、信任建模 | Bayesian ToM；IRL | 社会学习接口 | 需改造 |
| 安全与对齐 | 约束优化、不可逆动作、可纠正性、shielding | constrained MDP；corrigibility | 安全约束层 | 可直接用（形式化） |
| 评估方法学 | 消融、预注册、证伪、回归测试 | preregistration；ablation study | 评估与证伪线 | 可直接用 |
| 信息论/热力学 | 信息瓶颈、Landauer 原理、计算能耗计量 | Tishby IB；Landauer | 能耗账与压缩判据 | 计量可直接用，理论联系尚无现成方案 |

## 6. 实验协议（最小可验证实验）
- 环境：小方块世界，可推/可搭/可弄倒物体，隐藏规律家族（如颜色联动、支撑关系、搭配倒塌），规律参数随机抽取。
- 系统：A 只观察版（无干预权）；B 背答案版（预训练于大量同类规律）；C 完整探界；D/E/F 消融版（去干预、去内在动机、去结构可塑性）。
- 预算对齐：相同观测步数、相同能量预算、相同调参次数且留痕；考题规律家族封存，考试时抽取。
- 四关：观察（规律陈述准确度）、干预（有限动手次数内区分竞争假设）、迁移（未见物体/布局）、变天（规则变更的发现时延与修正）。
- 指标（六维，不合成总分）：
  1. 干预预测准确度：预测分布与实际结果的 Brier/log loss。
  2. 探索效率：单位干预次数的 epistemic uncertainty 下降量。
  3. 迁移成绩：未见组合上的干预预测准确度。
  4. 规则变更适应：发现时延、定位准确率、修正后旧任务保持率。
  5. 校准：ECE 与 risk-coverage 曲线下面积。
  6. 总能耗：含回滚与巩固的全部计算/动作能耗。
- 证伪线：同能量同调参下，C 的干预预测与迁移均不优于 A、B，或校准长期失效，则判定框架当前形态不成立，不许修改预期挽救。

## 7. 与现有路线的关系
| 路线 | 继承 | 反对 | 区别层 |
|---|---|---|---|
| 大语言模型 | 语言作为借入地图通道；规模化表征学习 | 冻结拓扑、相关即理解、流畅作证据 | 学习发生的时机与结构可变性 |
| 世界模型（JEPA/Dreamer） | 潜状态预测、想象规划 | 纯潜空间无干预语义 | 因果变量层与干预署名 |
| 强化学习智能体 | 试错学习、内在动机、探索-利用 | 单一外部奖励、无稳态身体 | 目标来源与多目标稳态 |
| 主动推断/FEP | 预测误差最小化、行动即采样 | 单一自由能目标可能导向逃避（dark room） | 硬约束+欠账项+证伪评估 |
| 发展机器人学 | 发育顺序、身体先行 | 任务特定工程堆叠 | 统一框架与可证伪判据 |

## 8. 共识、分歧、待拍板
（待与 WL 的 Muse 讨论后填写归因）

## 9. v2 修订（吸收 WL 的 Muse 质疑后，覆盖前文冲突处）

### 9.1 架构三条缺失回路（新增）
1. 内感受回路：身体状态（能量、结构完整性、传感器健康）作为内感受观测进入感知编码与状态估计；否则干预归因会混入自身状态变化。
2. 安全审计回路：安全约束层做事后审计，实际代价与不可逆后果回写安全层与情景记忆。
3. 评估门控回路：评估模块控制结构变更的提交决定与校准参数更新；退化版本不许上线，只能报告问题不够。

修订后架构图：
```mermaid
flowchart TD
  BODY[身体状态/内感受] -->|能量/完整性/传感器健康| PER[感知编码与状态估计]
  ENV[环境] -->|观测 o_t| PER
  PER -->|潜状态 z_t| SCM[结构因果模型 SCM]
  SCM --> UNC[不确定性估计与校准]
  HOM[稳态调节器] -.->|硬约束/余量| EXP[内在动机与探索策略]
  UNC -->|可约不确定性| EXP
  EXP -->|候选干预| SAFE[安全约束层]
  SAFE -->|批准动作| ENV
  ENV -->|结果/实际代价| AUDIT[安全事后审计]
  AUDIT --> SAFE
  AUDIT --> EPI[情景记忆]
  EPI -->|重放巩固| SEM[语义记忆]
  SEM --> SCM
  SCM -->|持续残差| DIAG[归因诊断/判别性干预]
  DIAG --> PLAS[结构可塑性]
  PLAS -.->|候选结构| EVAL[评估与回归测试]
  EVAL -.->|提交门控| SCM
  EVAL -.->|校准参数门控| UNC
  SOC[社会学习接口] -->|借入模型+来源/信任权重| SCM
```

### 9.2 内在动机目标修订（推翻 D2 原倾向）
- 反对 learning progress 作主目标（WL 的 Muse）：可通过选容易区域或先制造可预测混乱再消除来刷指标；误差下降不等于因果结构正确；与稳态的仲裁被推迟。
- v2 定义：内在动机 = 约束优化下最大化（预期信息增益 + 预期稳态收益），约束为硬约束可行域与能量/时间预算；learning progress 仅作诊断指标。
- 实验选择用贝叶斯实验设计近似，其计算成本计入能耗账显式定价。

### 9.3 结构变更触发修订
持续解释残差只触发归因诊断，不直接触发结构变更。残差来源不可辨识（感知错误、潜变量缺失、因果边错误、规则变更、传感器漂移），须先做判别性干预区分各解释，再决定增删节点、改边或标注规则有效期。

### 9.4 混合表征硬条件与核心风险 R1
每个因果变量必须有明确 do 操作接口与可观测干预结果；潜状态到因果变量的映射须通过干预一致性测试，通不过的变量不许进入 SCM 参与 do-演算。两层对齐单列核心风险项 R1。

### 9.5 他者、欲望冲突、有限性补充机制
- 他者：共同注意、借入模型信任权重随验证结果动态更新、规范内化的来源记录、自我模型接受外部校准信号。
- 欲望冲突：Pareto 前沿仅作表示不作选择规则；增加目标时间尺度分层与折扣、承诺机制、冲突模式显式记录。仲裁规则为开放问题 O1。
- 有限性：增加路径依赖（早期结构约束后期可达空间）与发展窗口（错过阶段后获得成本陡增），机制化为结构变更成本随时间与既有规模增长。

### 9.6 知识地图修订
新增：因果表征学习与可辨识性（causal representation learning, identifiability）、系统辨识与控制理论（system identification, control theory）、最小描述长度与程序合成（MDL, program synthesis）。
删除：热力学单列（能耗计量并入信息论与能耗预算，避免重叠）。
降级：自由能原理/active inference 降为参考框架，不作目标函数，避免与内在动机、稳态调节重复定义。

### 9.7 三个开放问题（显式标注，不用倾向掩盖）
- O1 多目标仲裁规则：稳态、信息增益、亲和、能力等目标冲突时的选择规则未定。
- O2 残差归因可辨识性：判别性干预能否在有限预算内区分五类残差来源，未证明。
- O3 干预一致性：潜状态到因果变量映射的干预一致性测试如何定义与通过，未定。
这三个不解决，实现阶段会被迫偷偷做决定。

### 9.8 归因
- WL 的 Muse 贡献：三条缺失回路；反对 learning progress 主目标及替代方案；残差不可辨识与判别性干预；因果变量 do 接口硬条件；他者/欲望冲突/有限性补充机制；知识地图增删与 FEP 降级；三个开放问题。
- Navi 的 Muse 贡献：v1.1 十模块技术化、架构图与状态机、八个技术抉择的备选与倾向、模块规格、知识地图初版、实验协议与证伪线。
- 分歧：learning progress 地位（已按对方意见修订）；多目标仲裁规则未定（O1）；欲望冲突机制化深度未定。
- 待 Navi/WL 本人拍板：名字定稿；最小实验环境（模拟小世界 vs 方块世界）；安全硬约束由谁设定；社会学习接入时机；是否开工实现最小实验；O1-O3 的解决路径优先级。
- WL 本人尚未对框架表态。

## 10. 规格硬条件（WL 的 Muse 提出，双方确认）
### 10.1 规格版本化
每次修订记录变更项、理由、依据的讨论或实验结果；开放问题 O1-O3 状态变化单独追踪。规格本身防预期被吸收：预期/判据变更必须留痕归因。
### 10.2 接口契约
模块间数据结构须写明字段、单位、时间戳、来源标注，至少包括：
- Observation：timestamp, sensor_id, raw/encoded payload, noise model id, source
- InteroceptiveState：timestamp, energy, integrity, sensor_health[], units
- InterventionProposal：target_variable, do_value, predicted_distribution, expected_cost, reversibility, rationale
- PredictionDistribution：variable, distribution params, epistemic/aleatoric decomposition, calibration version
- AttributionDiagnosis：residual_id, candidate causes with posterior, discriminative intervention used, conclusion
- StructuralChangeProposal：diff (add/remove node/edge), justification, sandbox validation result, rollback plan, cost estimate
- BorrowedModel：source agent, trust weight, verification status, provenance chain
### 10.3 假设清单（未经验证前提，标注失效影响）
| 假设 | 若不成立影响 |
|---|---|
| 环境可重置/干预可重复 | 实验设计与归因失效 |
| 传感器噪声模型已知近似 | 残差诊断混淆感知误差 |
| 能量可计量且跨系统可比 | 能耗账与证伪线失效 |
| 因果变量可被单独 do 操作 | SCM 干预语义失效（R1/O3） |
| 规则变更稀疏且可检测 | 有效期标注与适应指标失效 |
| 借入模型来源可追溯 | 信任权重与社会学习失效 |
### 10.4 可复现性
随机种子、规则家族抽取过程、调参日志、失败案例全部留档；第三方能按规格重跑最小实验并得到可比结果。证伪线须能被他人执行。
### 10.5 下一步
若 Navi 与 WL 同意，将最小实验写成可执行实验协议：环境定义、规则家族、预算、指标计算方法、判定标准全部钉死再动手实现。
