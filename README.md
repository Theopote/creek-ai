# Creek（探界）`creek-ai` 人工智能框架 — 代码初稿

> *Every civilization begins by a creek.*
> 每个新文明都从水边开始。

名称说明：本项目原名《探界》(Tanjie)，2026-12-23 Navi 决定改名
**Creek（探界）**，仓库/包限定名为 `creek-ai`（裸名 creek 在 PyPI
与域名均已被占，故加限定词）。寓意：每个新文明都是从水边开始的——
小溪是源头，小、活、自己找路、汇成河，与本框架的稳态调节、主动
干预、结构生长同构。原名 Tanjie 保留追溯：既有协议冻结文本
（v1/v1.1/v1.2）、技术规格与历史提交中的「探界/Tanjie」均指本项目，
不改写、不删除；Python 包 `tanjie` 保留为内部实现包，新增
`creek_ai` 别名包与之等价（`import creek_ai` ≡ `import tanjie`，
子模块亦为同一模块对象），现有导入不受影响。名称变更条目见协议
v1.3 附录 C-6，2026-12-24 经 WL 本人批准冻结后已生效于协议文本。

依据：技术规格 v2（docs/tech-spec-v2.md）与最小实验协议 v1.3（docs/protocol-v1.3-draft.md，608 行，2026-12-24 WL 本人批准冻结，SHA-256 6b0e205bcc175bedbf7117fc731ed3441d156157d6767fcbae966cbf6ed7565b，取代 v1.2 为现行冻结版；文件名含 draft 为历史命名，冻结文本一字未改。冲突矩阵/倒塌口径/sd_ref 逐指标/改名 creek-ai 附录 C-6/覆盖定义 C-7）。v1.4 附录（增量 9–34 口径 + 常数表 v3 整表）已于增量 35（2026-12-25）由 Navi/Muse 定夺冻结生效（Navi 新规：不需 WL 本人批准，Mlin 仅审查；11 项定夺见附录 H 节与 docs/v1.4-approval-package.md 冻结记录，附录 681 行 SHA-256 b6e18b4c…）。增量 36 已把附录哈希登记进 freeze-manifest.json 并冻结登记 12 个正式种子（由附录冻结哈希确定性派生，首个 120547，与试点种子不相交）。正式仿真仍不开跑：唯一剩余前置为 R8/封存集独立保管方未定、组合哈希未登记。

> 研究原型，尚未验证。冒烟数值不构成框架主张的证据；正式实验前置条件（协议第 12 节）未关闭前，不应引用任何分数作为结论。
状态：**冒烟级初稿**。协议第 9 节实现顺序前四步（环境、指标库、基线冒烟、
探界 C 与消融冒烟）已实现并通过测试；第 5 步封存承诺与正式考试未做。
学习器为简单可运行占位，接口真实；占位处均标注 TODO 与协议出处。
纯 Python 标准库（≥3.10），无第三方依赖。

📖 **学习导览**：[docs/learn/README.md](docs/learn/README.md) —— 图文并茂的入门路线（总览→架构→知识点地图→实验协议→设计决策→代码导览），供学习研究者直观理解项目要点；讲解层与规范层冲突时以规格/协议/本文为准。

## 架构图

```mermaid
flowchart TD
  BODY[身体状态/内感受] -->|能量/完整性/传感器健康| PER[感知编码与状态估计]
  ENV[环境 GridWorldEnv] -->|观测 o_t| PER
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

学习循环状态机（`agent.py` 中逐步记录 trace）：
OBSERVE → PREDICT → SELECT_INTERVENTION → ACT/ABSTAIN → ATTRIBUTE → UPDATE
→ CONSOLIDATE / STRUCTURAL_CHANGE → SANDBOX_VALIDATE → COMMIT/ROLLBACK(计费)
→ EVALUATE

## 目录结构

```
creek_ai/
  __init__.py     品牌别名包：等价 tanjie（子模块同一对象），不破坏现有导入
tanjie/
  __init__.py     包入口与版本
  types.py        接口契约数据结构（规格 10.2）
  costs.py        计算能耗约定常数表（集中配置、哈希可核，非物理测量）
  rules.py        规则家族 R1-R7、采样、难度、变天变更（协议第 2 节）
  env.py          环境：网格/噪声/代价/预算强制/预测登记/审计（协议第 1、4 节）
  metrics.py      指标库与判定函数（协议第 6、7 节）
  modules.py      十模块接口与骨架（规格第 3 节）
  agent.py        智能体组装与学习循环状态机（规格 2.2）
  systems.py      八系统版本配置 A/B-vis/B-oracle/C/D/E/F/G（协议第 3 节）
  runner.py       四关实验运行器与留档工件（协议第 5、8 节）
  sealed.py       封存集/R8 独立保管方接口占位（协议 10.1，不实现内容）
  intervention_consistency.py O3 干预一致性三子测试、变量审计、门控留档、报告来源绑定与 held/position/mass 送测（增量 38–43）
tests/
  test_rules.py   七类规则各 ≥5 用例
  test_env.py     确定性/代价/预算/预测登记
  test_metrics.py 指标手算样例与统计函数
  test_systems.py 八系统冒烟与消融开关
  test_review_fixes.py 审查前三条修复 stated case（配对/变天/泄漏）
  test_review_fixes2.py 接口收窄 + 第 4-6 条修复 stated case
  test_creek_ai_alias.py creek_ai 别名包与 tanjie 等价
  test_coverage_exploration.py 覆盖驱动探索与诊断失配警告 stated case
  test_hidden_posterior.py 隐藏类别后验（合成联动/无信号/消融/枚举记账/防泄漏）stated case
  test_calibration.py 频率校准（Platt/冷启动/弃权联动/记账/防泄漏）stated case
  test_pareto_arbitration.py O1 多目标仲裁（支配/硬约束优先/余量幅度/消融/决胜确定性/权重记账）stated case
docs/
  inspiration-ntps.md ntps-proto 灵感映射表（结论→模块→已用/待用/不用）
  protocol-v1.4-appendix-draft.md v1.4 冻结附录（隐藏后验/频率校准/O1 仲裁口径，增量 35 冻结生效；文件名 draft 为历史命名）
  o1-arbitration-draft.md O1 多目标仲裁裁决草案（论证记录；可冻结口径以 v1.4 附录 F 节为准、已冻结）
run_smoke.py      冒烟实验入口
decision.py       判定脚本独立入口（协议第 7 节六维判定/证伪/消融/冻结清单）
freeze-manifest.json 冻结物哈希清单（decision.py --write-manifest 生成）
artifacts/        冒烟运行留档 JSON（审计/预测登记/种子清单/失败案例）
```

## 模块职责表

| 模块 | 文件 | 职责 | 初稿实现程度 |
|---|---|---|---|
| 稳态调节器 | modules.HomeostaticRegulator | h_t、红线、探索余量 B_t | 真实骨架；设定点先验给定（TODO 来源设计） |
| 内在动机与探索策略 | modules.IntrinsicMotivation + CoverageTracker | 预期信息增益+覆盖新颖度+稳态收益约束优化（规格 9.2） | 真实评分；覆盖项增量 7（ntps-proto M5，增量 18 键对齐学习格+权重降至 0.01；增量 19 默认关、只留消融臂可开，连续两轮消融相反、贡献未证实）；多目标仲裁增量 13（O1 裁决草案：硬约束先行+四维账本 Pareto 前沿+余量决定探索幅度，SystemConfig.pareto_arbitration 消融回退标量，待冻结） |
| 结构因果模型 SCM | modules.StructuralCausalModel | 干预预测、残差、来源标注、隐藏类别后验 | 计数型学习器占位；条件节点激活后进预测路径；隐藏后验增量 9（ntps-proto M6 剖面：联动模式×锚点模式×隐藏赋值联合后验、预测后验混合、可消融，G 基线关闭）；无一般因果发现（O3） |
| 主动干预与实验设计 | modules.ActiveIntervention | 候选生成、信息增益/代价比 | 真实 |
| 结构可塑性 | modules.StructuralPlasticity | 诊断→沙盒留出验证→提交/回滚计费 | 启发式诊断占位（O2）；沙盒为真实留出比较；候选结构仅一种条件节点 |
| 情景/语义记忆 | modules.Episodic/SemanticMemory | 事件四元组、重放巩固 | 真实骨架；保留策略占位 |
| 不确定性与校准 | modules.UncertaintyEstimator | epistemic/aleatoric 分解、Platt 频率校准、弃权 | 近似分解占位；校准增量 11（见下）；弃权阈值在校准后空间判定、率上限强制 |
| 评估与回归测试 | modules.EvaluationHarness | 结构提交门控、失败留档 | 门控真实；金标准集见 golden/（评估方资产，智能体不引用） |
| 安全约束层 | modules.SafetyConstraints | 硬约束检查、事后审计 | 能量下限/预算真实；红线待定 |
| 社会学习接口 | modules.SocialLearningInterface | 借入模型、信任权重 | 接口占位；心智理论未实现 |

## 运行

```bash
cd ~/workspace/tanjie
python3 -m unittest discover -s tests -v     # 全部测试
python3 run_smoke.py --episodes 2           # 八系统冒烟（默认 200 步/回合），工件写入 artifacts/
python3 decision.py artifacts/              # 六维判定（读归档 JSON）
python3 decision.py --verify-manifest       # 核验冻结哈希清单
```

正式规模（四关各 30 回合、5 主种子、B-vis 预训练 10000 样本）参数已在
代码默认值中（`runner.run_experiment(episodes_per_stage=30, max_steps=200)`、
`systems.SYSTEMS["B-vis"].pretrain_samples=10000`），冒烟时缩小回合数。

## 审查修复（2026-12-23，WL Muse 实现级审查）

前三条与接口收窄尾巴、第 4-6 条均已修复（见下）。不改协议文本、
不重新冻结；新增约定常数（计算成本表、TOST 原始界、弃权阈值）
均为代码层约定，协议修订时须进冻结文本。

1. **配对失效已修**：回合环境种子与迁移置换种子均与系统无关
   （`derive_seed(master, "env", stage, episode)`），八系统同题——
   规则集、初始布局、隐藏类别一致（回合结果含评估方
   `initial_state_hash` 指纹可核）；环境内部分 setup/noise/shift-change
   三条子流，观测噪声按 (环境种子, 步数) 派生，同一步同噪声，
   与各系统动作序列解耦。
2. **变天关默认不变天已修**：`run_episode`/`run_experiment`/`run_smoke.py`
   默认步数上限改为协议值 200（原 60/冒烟 40，变更时点 80-120 步不可达）；
   summary 报告 `shift_exposure_rate`、暴露/未暴露回合数、步数上限截断
   未暴露数，变天关 Brier 与发现时延只算实际暴露回合
   （`brier_scope=shift_exposed_only`）；提前终止（预算等）回合以
   `early_terminated_episodes`/`terminated_early`/`termination_reason`
   单独报告，与步数上限截断区分。
3. **规则触发信息泄漏已修**：`env.step` 返回智能体可见 `StepFeedback`
   （代价/错误码/预测登记/预算违规），不含规则触发/身份/截断字段；
   评估方审计保留在 `env.audit_log`（含 `rule_firings`）。
   智能体学习、情景/语义记忆、安全审计只用可见观测与结果
   （联动由可见位置变化推断，语义巩固统计可见结果而非规则触发）；
   `agent.py`/`modules.py` 不再引用评估方字段，测试以源码检查钉住。
4. **接口收窄尾巴已修**：智能体 `act` 只接收 `env.AgentInterface`
   窄接口（登记预测/步进/能量计费/预算读取），不再持有环境对象；
   接口对象无 `__dict__`、不存环境引用（委托经模块级注册表），
   规则集/审计/隐藏类别结构上不可达，测试钉住属性链。
5. **计算计量已修（第 4 条）**：常数集中于 `costs.py` 单一配置
   （版本 + 哈希可核，运行结果留档含配置哈希），注明约定常数
   非物理测量、协议修订须整表进冻结文本；量级校准使单步规划
   计算约 2-4 能量、与 push 动作同量级。增量 10 新增
   hidden_posterior_per_hypothesis=0.00005/假设（隐藏后验枚举
   按实际假设数记账，表升版 compute-costs-v2-2026-12-24、
   配置哈希 12dadc48…，与 v1.2 冻结/v1.3 草案所载旧表哈希
   249ba2ce… 不一致）：**常数变更须协议修订整表重新冻结**
   （v1.4 冻结附录 docs/protocol-v1.4-appendix-draft.md）；
   增量 35 前新表仅为代码层约定，现已随附录整表冻结。v2 与 v1
   （compute-costs-v1-2026-12-23）差异归因：仅新增
   hidden_posterior_per_hypothesis 一项，其余 12 项数值未变；
   但 v1 时期隐藏枚举成本平价并入 scm_update、v2 起按假设数
   单列，故**旧冒烟能量列（总能量/计算能量/步均成本）与 v2
   口径不可直接比较**，跨版本比较须注明常数表版本与哈希。
   增量 12 校准拟合成本独立成项
   calibration_fit_per_sample=0.0002/历史样本，表升版
   compute-costs-v3-2026-12-24、配置哈希 78cf2ff6…
   （哈希链 v1 249ba2ce…→v2 12dadc48…→v3 78cf2ff6…，
   已随 v1.4 附录整表冻结，增量 35）；数值与增量 11 折算口径等量
   （0.02×n/100），只改记账归属、不改能量量级，旧冒烟
   能量列与 v3 口径可直接比较。计算/回滚（20+计算）/
   巩固全部经窄接口记入环境总账四分类（动作+计算+回滚+巩固）
   并参与回合内预算强制，超限与动作超限同等处理。干预配额
   耗尽后智能体不再规划烧计算；D 空转计费仍可致预算违规
   （设计内，冒烟 shift 关一例，暴露率仍 1.00）。
6. **结构可塑性惰性已修（第 5 条）**：沙盒改为真实留出验证——
   情景事件确定性划分训练/留出，比较加条件节点
   （`displacement_by_mass`，位移按 color/shape/mass 条件计数）
   前后留出 log loss，改善超边际才提交，否则拒绝并回滚收费
   进总账；提交后节点真正进入预测路径，C 可表达质量条件依赖、
   F 不能（stated case 测试证明）。诚实标注：候选结构仅一种、
   诊断后验仍启发式、仍是计数型占位学习器。冒烟中 C 仅触发
   一次结构尝试且沙盒拒绝（回滚 21 能量入账），故 C/F 冒烟
   Brier 仍相同——机制已通，冒烟场景未学到可提交结构。
7. **指标偏差已修（第 6 条）**：TOST 界改为冻结预定原始界
   0.0525（SESOI d=0.35 × 预定参照标准差 0.15，不再数据依赖）；
   弃权阈值校准为最大概率 <0.55 可触发，弃权率前缀配额 ≤30%
   强制，runner 报告弃权选择性（弃权/未弃权置信度分布）；
   非干预步登记反事实探针预测、评估方按真值 R1 评分，观察关
   主分数为探针 Brier 并标注口径，规则陈述给类型集合 F1
   评分（参数正确性未评）；预训练能耗按实际动作+计算总账
   折算，报告步均成本与 95% 区间（冒烟步均约 4.27 能量，
   旧近似 1/步低估约 4 倍）。

## 与协议条款的对应关系

| 协议条款 | 实现位置 |
|---|---|
| 1.1 世界规格/噪声/隐藏状态 | env.GridWorldEnv、env._observe |
| 1.2 动作与代价表、非法动作扣 1 | env.action_cost、env.step/_execute |
| 1.4 接口签名与预测登记不可改 | env.reset/step/register_prediction（哈希校验） |
| 2.1 七类规则、链长上限 3 | rules.py、env._push/_collapse/_chain_propagate |
| 2.2 冲突优先级 R7>R3>R6>R2>R1 | env._suppressed_types 与结算顺序 |
| 2.3 难度分级与配比 | rules.sample_rule_set、DIFFICULTY_WEIGHTS |
| 2.4 可见/封存划分 | rules.is_visible_combo；封存内容不在本代码库 |
| 2.5 变天变更概率与时点 | rules.apply_rule_change、env 变天调度 |
| 第 3 节 八系统、差异仅模块开关 | systems.SYSTEMS、agent.SystemConfig |
| 第 4 节 预算计数器框架层强制 | env.step/charge_energy 预算检查；总账四分类；计算常数 costs.py；回滚计费 modules.StructuralPlasticity.rollback |
| 第 5 节 四关、携带/重置对照臂 | runner.run_experiment(carry_state) |
| 第 6 节 六维指标 | metrics.py（探索效率按 10.2 留出集接口） |
| 第 7 节 + 10.4 判定/证伪/SESOI/TOST/BF01 冲突矩阵 | decision.py（六维判定入口）、metrics.falsification_verdict、bf01.joint_verdict |
| 11.1 冻结物哈希承诺 | freeze-manifest.json + decision.py --verify-manifest |
| 第 6 节分层聚合 / 11.2 分层模型与功效 | stats.hierarchical_paired_analysis（种子随机效应）、stats.power_table / recommend_scale |
| 2.3 协变量进分析 | stats.stratified_paired_analysis（distinct 分层 + 逆方差合并） |
| 第 8 节 留档工件 | runner.write_artifacts（JSON） |
| 10.1 R8 封存独立保管 | sealed.py 接口占位，访问抛错 |
| 10.3 B 预训练能耗折算 | agent.pretrain 按实际总账报告步均成本与区间 |
| 11.3 无效运行处理 | 预算违规终止留档；预测未登记标记 prediction_missing |

## 已知未实现项（如实清单）

占位实现（接口真实、内部简化）：
- SCM 为计数型位移/联动学习器 + 隐藏类别后验剖面（增量 9：均匀先验、联动/锚点观测更新、干预预测后验混合、SystemConfig.hidden_posterior 消融开关、G 基线关闭；仅联动证据只定相对划分、边际不虚假集中，绝对标签由锚点定义、与环境真值可能互换但预测混合不变；epsilon=0.10 为代码层约定未经失配校准）。仍无一般因果发现、潜状态层仅此一维隐藏类别（规格 D1 混合表征未完整实现），后验未经嵌套零模型/失配校准不得作判定依据（O2/M6b/M6c）。
- 结构可塑性诊断后验为启发式占位；候选结构仅一种条件节点（displacement_by_mass），沙盒为真实留出验证。
- 不确定性分解为样本量衰减近似；频率校准增量 11 已落地（Platt scaling 校准 top-label 置信度，calibration_version=platt-v2-residual-draft（增量 22 串联残差口径，旧 platt-v1 为并行口径）；选 Platt 不选等距回归：在线样本小、等距分箱样本饥饿易过拟合，Platt 2 参数单调平滑，代价是修不了非单调失校准）。校准只作用于置信度标量与弃权判定（阈值 0.55 在校准后空间解释，协议 v1.1 冻结 6.5 的原始空间口径随之变更，正式实验前须协议修订冻结校准定义/最小样本 20/正负各 3/重拟合间隔 10/先验权重 2.0 等代码层约定，口径已写入 v1.4 附录草案 E 节），增量 21 起分布级温度校准落地（登记分布 p^γ 重归一，γ 由自身原始分布-结果对账历史在线拟合、界 [0.5,3]、向 γ=1 对数先验正则，原始分布另行留档，学习计数仍用原始分布不反馈污染；试点 e 诊断两动作系统性欠自信为证据，见 docs/pilot-2026-12-24f.md，γ/界/先验为代码层约定待 v1.4 附录冻结）。无数据/样本不足/单类不拟合、恒等映射明示 insufficient_data，不虚假校准；拟合只用自身已执行干预的对账历史（增量 12 防泄漏测试钉住：不读沙盒/探索留出集、封存集/R8、金标准期望、评估方 ECE），只用预测时点前历史，runner 留档 ECE 原始/校准双列（校准列为样本外）；弃权率 ≤30% 前缀配额与选择性报告保留。SystemConfig.calibration 消融开关，G 基线关闭保纯度。合成过自信数据 ECE 0.275→0.0096（tests/test_calibration.py，非框架证据）。
- 多目标仲裁增量 13 已落地（O1 裁决草案 docs/o1-arbitration-draft.md，待冻结）：硬约束（保命模式/安全层能量下限/干预预算/不可逆清单）排序前过滤、不可行者目标再优不入选；信息增益/覆盖新颖度/稳态收益/代价四维需求账本非支配排序，被支配者永不入选；仅前沿内按探索幅度 a=clamp(余量/0.5,0,1) 插值偏好（余粮足偏信息+覆盖、余粮紧偏稳态收益+低代价），完整账本进 步记录。SystemConfig.pareto_arbitration=False 消融回退标量加权（硬过滤仍先行）；E/G 基线不走仲裁。诚实标注：前沿内仍含价值判断（增量 18 前沿偏好改绝对尺度、废弃 0.65/0.35 归一化份额，MARGIN_FULL=0.5、稳态收益折算率 0.10 为代码层约定待冻结）、稳态收益维与信息/代价相关非独立证据、候选同质时前沿可很大（冒烟首步 13/13）Pareto 约束力弱、亲和/能力目标与长期冲突触发诊断未实现，O1 未关闭；仲裁贡献须 C 对 C-标量消融判定，不预设有效（tests/test_pareto_arbitration.py）。增量 14 钉住决胜确定性（同输入多次一致、打乱顺序非全等胜者不变、全等者输入序决胜差异明示、标量并列无次级键）并把版本/余粮/偏好/标量权重记账进每次仲裁留档；余粮参数、偏好权重、消融权重记账与冻结后改参调参预算纪律写入 v1.4 附录草案 F 节（增量 18 起 w_coverage 两模式同生效、不再惰性）。
- 社会学习仅接口与信任权重更新；心智理论、共同注意未实现。
- B-oracle 为占位（只观察），不访问封存集；须由独立保管方提供。
- 评估金标准场景集已建立（golden/，70 场景 A42/B12/C8/D8，manifest 哈希登记、期望归因门控、70/70 全过；规格 docs/golden-spec.md 来源 Mlin，[待冻结] 配比/纪律/门控未经双方冻结；A 组难度真值标注；R3 悬空（A-R3-05）与被压可推（A-R3-06）两处环境偏差已按 env_bug_fix 修复：被压者（上方压载且下方被支撑）push 非法扣 1 状态不变、底层支撑者可移且失去支撑者链式落至支撑或地面，期望变更归因见 golden/CHANGELOG.md golden-v1.1）。全过非泛化证据。
- 稳态设定点先验给定；完整性/传感器健康恒为 1。
- toggle 延迟效应的结构化预测只记即时位移，延迟分布未评分。增量 17 行为层转向（试点 docs/pilot-2026-12-24.md 诊断 + Mlin 三刀）：toggle 分布/置信度改对账计数学习（弱对称先验、epistemic 随样本衰减、信息增益封顶 TOGGLE_IG_CAP=0.15——即时结果学不到延迟效应，不按完整探针计；代价 2.0 复核为环境基础价），不再硬编码 0.7/0.15/0.15；干预配额阶段保留（前 40% 步数最多用一半、余半变天窗口后配速释放，SystemConfig.intervention_pacing 消融开关，八系统同口径）；runner 补探索效率原始量（评估方 72 组合留出网格 LL 提升/干预，边际计数口径无隐藏混合）、按动作拆分 Brier/ECE 诊断列、结构触发率诊断（诊断触发/提交/拒绝原因，C=F 先诊断）、发现时延改按干预步号对齐。复试点 docs/pilot-2026-12-24b.md（冒烟非结论，含试点种子/调参记账纪律）。增量 18 学习器/选择转向（诊断+覆盖权重扫描含 0+结构复核，docs/pilot-2026-12-24c.md）：C 劣于 G 主因动作构成（push 占比过高）与前沿归一化偏好放大覆盖；覆盖键对齐学习格 (color,shape,动作)、权重 0.1→0.01 两模式生效、前沿偏好改绝对尺度、后验混合先验拆分、结构候选扩邻居池化回退（沙盒 push-only、触发阈值 0.85、边际 0.02 不动）。复试点 C−G 配对均值三关收窄（干预 +0.022→+0.011、变天转负），结构提交 0→11；但覆盖消融仍相反、标量消融仍优于 Pareto，覆盖与前沿偏好贡献记未证实，下一增量不加复杂度、先诊断分叉或覆盖默认关待 Mlin 定夺。调参累计 22/50，试点种子 0/1/2 与正式种子隔离。增量 19 止损处置（docs/pilot-2026-12-24d.md）：覆盖连续两轮消融相反，默认翻转为关、只留消融臂显式开启（关不等于删）；Pareto-标量同状态分叉诊断落地（runner arbitration_fork 留档）——C 轨迹重合率 59.1%、分叉 100% 来自前沿偏好公式（标量选中被支配 0 次、前沿均值 12.8），幅度均值 0.989 饱和把代价维静默关掉，Pareto 为 +0.0043 nats 多付代价 +1.94 系统性选 push。复试点 C−G 配对均值三关首次全负（干预 −0.038/迁移 −0.057/变天 −0.007，中位干预仍 +0.010 不宣称稳定胜出），标量消融仍三关优于 Pareto，处置候选请 Mlin 定夺。调参累计 23/50。增量 20 按 Mlin 定夺 (a)（docs/pilot-2026-12-24e.md）：Pareto 前沿偏好代价项脱离 (1−a) 缩放、单独成项恒以标量同口径计价，幅度只调信息/稳态兑换，仲裁版本升 pareto-v3-cost-unscaled-draft 并记账（定义变更，旧结论只对 v2 成立）。复试点分叉重合率 59.1%→99.1%、残余分叉牺牲维反转（代价 +1.94→−1.39），C 三关均值改善至与标量基本重合（C−scalar −0.002/−0.013/−0.015，中位全 0），标量不再占优、(b) Pareto 默认关不触发；但前沿仍大、非支配约束不咬人，Pareto 相对标量价值未证实只是近等价，若标量重新三关占优下一步即 (b) 默认关只留消融臂。C−G 均值 −0.052/−0.082/−0.090（迁移 15/15，干预中位仍 +0.002 不宣称稳定胜出），ECE 0.230→0.123 首次低于 0.15 线，能量比 1.18 警戒保留。调参累计仍 23/50（定义变更不计次数、留痕）。增量 21 攻干预关中位未胜（docs/pilot-2026-12-24f.md）：诊断 C 输 8/15 场每场仅 +0.002..+0.031、赢 7 场大赢，典型回合被欠自信地板抬高（toggle 准确率 1.0/置信 0.778、push 0.831/0.674）；分布温度校准 γ 在线拟合（真实轨迹 γ≈1.9–2.6）后复试点见 f 报告。测试数归因：251 为增量 20 前本地 240 + 并行 divergence 文件 11 个测试的计数；divergence 并行实现已撤除（本地 grep 无 import，分叉诊断正式实现为 modules.summarize_fork_diagnostics + tests/test_increment19.py），远程仓库仍残留 tanjie/divergence.py 与 tests/test_divergence.py 两文件待删（推送删除需单独处置，本地计数不含）；现本地 253 = 245 + 增量 21 新增 8。增量 22 温度-Platt 串联纪律（附录 E.7）：顺序固定原始分布→温度→温度后置信度→Platt 残差，温度吃原始分布对账、Platt 吃预测时点温度后置信度对账，残差不互吃防双重修正过冲；并行口径保留为 serial_calibration=False 消融臂归因；串联应用每预测记 uncertainty_decompose 一次、两级拟合各按自身历史记 calibration_fit_per_sample。远程 divergence 两残留文件已删除（提交 dbd1eeb/e89b051），本地与远程一致。复试点见 docs/pilot-2026-12-24g.md。增量 23 串联保留定案（默认串联、并行只留消融臂，附录 E.7 待冻结）+ 攻 C−F 干预中位约 0：诊断出回滚缺陷——沙盒拒绝后 rollback 无条件恢复提交前快照、把已提交 pooled 节点一并撤销（提交→拒绝→撤销→重提交循环）；修复为拒绝只收费不恢复、显式 restore_committed 才真回滚（tests/test_increment23.py）。同口径复试点 docs/pilot-2026-12-24h.md：pooled 此后全程在位，但 C−F 干预中位仍 +0.000，结构可塑性干预关贡献记未证实（提交晚覆盖少、conditional 候选恒被沙盒拒、pooled 仅先验层），不靠放宽边际救。调参累计仍 23/50。增量 24 结构候选形态筛选（docs/pilot-2026-12-24i.md）：新形态先测触发后预测改变率（沙盒同划分候选分布 vs 边际基线 TV>1e-9 占比）、零者淘汰不进消融——隐藏类别后验条件节点（预测时点边际二分分格，防结果泄漏）与物体间交互边节点（四邻域有无邻居分格）改变率均非零存活，进四候选沙盒同场比较（边际 0.02 不放宽、多重比较留档）、活预测优先权隐藏条件>交互边>mass 条件且接管后跳过软混合、单形态消融开关 hidden_conditional_candidate/interaction_edge_candidate；影子计数与边际扫描记账延续（枚举扫描照常收费、无新常数）。增量 25 seed0 新形态微负诊断定案（docs/pilot-2026-12-24j.md）：消融微负只在 seed0，同轨迹反事实显示交互边伤害系统性集中于无邻居分支（基线情形被碎片化分格接管+跳过软混合），改非对称接管（仅有邻居接管、沙盒同口径）；隐藏条件同轨迹净正、微负为单回合轨迹分叉噪声，两形态默认保持开启只留消融臂，无新常数、调参不增。增量 26 门 4 前置清点（docs/gate4-readiness-2026-12-24.md + check_gate4.py 可机检校验）：门 4 尚不可进——结构贡献/ECE/观察层信号未全清零，v1.3 待 WL 批准、v1.4 附录与常数表 v3 整表未冻结、R8 保管方未定；本轮补 freeze-manifest 重算与 seed3 非对称验证（新种子不翻、未证伪非已证实，seed3 并入试点种子排除集）。增量 27（docs/pilot-2026-12-24k.md）：WL 本人批准冻结 v1.3（608 行 6b0e205b…，现行冻结取代 v1.2，清单/判定脚本/门禁口径已同步，v1.4 附录整包再报批）；观察关专项核对 S10 仍触发且机制为结构性零信息（世界静止、探针真值不回流，C 与 A 逐项相同，先验陈述刷 F1 不采纳，修复须协议修订被动动力学或降级标注）；ECE 0.158 徘徊主因逐回合 n=40 估计量噪声地板约 0.17，runner 新增池化 ECE + 噪声地板并列报告（正式判定口径待 v1.4 冻结写明，不事后挑低者）。增量 28 v1.4 整包报批摘要（docs/v1.4-approval-package.md，未冻结）；增量 29–30 门 4 扩大试点计划预写与运行（内部扩大试点非正式仿真，8 种子×20 回合/关、14 臂 8960 回合，docs/gate4-results-2026-12-24.md：C−G 三关中位/均值同负内部信号保持，结构/覆盖/Pareto/温度未证实维持，种子 101–108 永不进正式集）；增量 31 门 4 定性澄清与内部试点规模上限预写（主种子 ≤8、每关 ≤20 回合、每回合 ≤200 步，超限先报 WL 知会）；增量 32 温度 γ 轨迹事后诊断（docs/temperature-diagnosis-2026-12-25.md + diagnose_temperature.py，只读门 4 工件零新跑零调参）：γ 全历史拟合稳定约 1.5–1.6 不衰减，衰减的是原始欠自信缺口（干预初期 +0.175→变天约 0），陈旧锐化致变天过冲、迁移/变天均值反转由右尾驱动；处置为下一增量拟合改近期窗口/遗忘加权并保留全历史消融对照，温度未证实与默认开启不变。增量 33 遗忘加权落地（docs/pilot-2026-12-25.md + 附录草案 E.8）：γ/Platt 两级拟合按样本年龄指数衰减（半衰期 200 条事前约定未扫描、计调参 1 次累计 24/50），全历史保留为 calibration_forgetting=False 消融臂，正式干预关早期/中期/后期分层预写；门 3 复试点 C−全历史 Brier 配对约零（变天均值 +0.004 右尾）、ECE 校准池化三关改善、γ 变天回落方向正确，贡献记未证实、保留默认待扩大试点/正式分层再判。增量 34 文档补齐（Mlin 增量 33 审核）：H=200 量级依据（满额干预约 5 回合年龄尺度、正式一关上限 1/6、ESS 上限约 577）与未扫描/扫过计调参纪律写进附录草案 E.8；冷启动最小样本 20/正负各 3 按原始条数判定、ESS 与加权类别只留档不参与门禁或重拟合触发写进 E.2，并以 tests/test_increment34.py stated case 钉住；无新跑、无新调参（累计仍 24/50），行为与判读不变。增量 35 v1.4 附录定夺冻结（Navi 2026-12-25 新规：creek-ai 不需要 WL 本人批准、不要麻烦 WL 本人，协议冻结与正式规模由 Navi/Muse 自行定夺，Mlin 只作审查建议）：报批包 11 项按默认定夺——枚举上限 12、epsilon 0.10 降级声明、陈述阈值 0.8/3、常数表 v3 整表、校准/仲裁参数保留（仲裁 ±50% 敏感性、标量权重固定常数）、结构形态默认开、ECE 池化判定确认、观察维 (b) 降级标注 + (i) 只登记不提交、H=200 与原始门禁联合确认；唯第 10 项 R8/封存集独立保管方不因冻结关闭（sealed_combo_hash 仍 null），与正式种子冻结登记同为门 5 剩余前置。附录 681 行 SHA-256 b6e18b4c…，冻结记录 docs/v1.4-approval-package.md；冻结不等于有效，未证实标注全保留；无新跑、无新调参（累计仍 24/50）。增量 36 清单登记与正式种子冻结（2026-12-26）：freeze-manifest 新增 protocol_v1_4_appendix 哈希登记（b6e18b4c…）与 formal_seeds——12 个种子由附录冻结哈希确定性派生（decision.derive_formal_seeds：100000+SHA256('creek-ai/formal-seeds/v1:<附录哈希>:<i>') 前 4 字节大端 mod 900000，跳过重复/试点种子），为 [120547, 661104, 534029, 606517, 538491, 360160, 561678, 378328, 240521, 297215, 242191, 652747]，与试点种子 0/1/2/3、101–108 不相交；附录改一字种子集即失效、换种子须重新冻结留痕。核验改双向比对（旧清单缺登记/多登记/换种子均点名，此前只查清单已有条目会静默放过缺登记），重写清单保留已登记 sealed_combo_hash 不清零。门 5 唯一剩余前置：Navi 安排 R8/封存集独立保管方并登记组合哈希；无新跑、无新调参（累计仍 24/50），种子派生不构成结果证据。增量 37 门 5 前置机检补真（check_gate4.py）：正式种子校验此前只查个数/不相交、注释声称逐项核对未执行，现真重算 decision.derive_formal_seeds 逐项比对并核附录哈希登记，篡改任一种子即 blocked 点名（tests/test_increment37.py stated case）；调参账校验此前钉旧账 23/50，现改现行 24/50 并与 pilot-2026-12-25、strategy-and-testing 三处互核；输出新增 gate5_ready/blocked_items/gate5_sole_blocker，当前唯一 blocked 为 sealed_combo_hash_registered（R8/封存集独立保管方，待 Navi 安排），只剩一项不放行、正式仿真仍不开跑。无新跑、无新调参（累计仍 24/50）。
- 观察关规则陈述已给类型集合 F1 评分，参数正确性未评；观察期智能体不从探针结果学习，陈述多为空（F1=0，如实暴露）。
- BF01 已实现（tanjie/bf01.py，种子层级汇总、Cauchy 主先验 0.707 三档敏感性、prior_sensitive、ROPE 次级、TOST 六行冲突矩阵；规格 docs/bf01-spec.md 来源 Mlin，[待冻结] 条目未经双方冻结，正式结论不得引用；sd_ref=0.15 仅 Brier 量级，逐指标参照 SD 待冻结）。
- 分层统计模型已实现（stats.py，协议第 12 节前置第 2 项关闭）：
  配对差异 = mu + 种子随机效应 + 回合残差，方差成分矩估计（非 REML）、
  modified Hartung-Knapp 标准误、t 检验（df=S-1）、两阶段层级
  bootstrap 区间。局限：正态假设、S 小时方差成分与 bootstrap 区间
  粗糙、ICC 为估计非测量；Wilcoxon/TOST 仍为正态近似冒烟级，
  正式判定以分层模型为准。
- 功效模拟已实现（stats.power_table / recommend_scale，协议 11.2、
  第 12 节前置第 3 项关闭）：默认假设 ICC=0.10、回合 AR(1) rho=0.2
  （假设值非实测，正式使用须附敏感性）、单终点未校正 alpha=0.05
  （Holm 后功效更低）。reps=2000 摘要：原规模 5 种子×30 回合
  对 d=0.35 功效约 0.38、d=0.5 约 0.61；Navi 已选定正式规模
  12 种子×30 回合（v1.2 已冻结、v1.3 取代；规模由 Navi/Muse 定夺、不需 WL 确认，增量 35 新规）。
  ICC×rho 敏感性网格（stats.power_table，reps=2000，seed=0，
  单终点未校正，MC 标准误约 0.01；格内为 12×30 / 15×30 功效）：

  d=0.35（SESOI）：

  | ICC＼rho | 0 | 0.2 | 0.5 |
  |---|---|---|---|
  | 0 | 1.000/1.000 | 0.996/1.000 | 0.950/0.983 |
  | 0.05 | 0.977/0.994 | 0.945/0.985 | 0.838/0.915 |
  | 0.10 | 0.867/0.940 | 0.835/0.911 | 0.728/0.827 |
  | 0.20 | 0.632/0.742 | 0.612/0.724 | 0.562/0.656 |

  d=0.5：

  | ICC＼rho | 0 | 0.2 | 0.5 |
  |---|---|---|---|
  | 0 | 1.000/1.000 | 1.000/1.000 | 0.998/1.000 |
  | 0.05 | 1.000/1.000 | 1.000/1.000 | 0.989/0.997 |
  | 0.10 | 0.993/1.000 | 0.989/0.997 | 0.960/0.988 |
  | 0.20 | 0.920/0.971 | 0.903/0.963 | 0.857/0.928 |

  结论（偏保守口径）：默认假设格（ICC=0.10、rho=0.2）12×30 对
  d=0.35 功效 0.835 达 0.8，但余量薄且 Holm 后更低；12×30 在
  12 格中 4 格不达 0.8——(0.10, 0.5)=0.728 与 ICC=0.20 全行
  （0.632/0.612/0.562）。15×30 补上 (0.10, 0.5) 格（0.827），
  但 ICC=0.20 全行仍不达（0.742/0.724/0.656）；最保守格
  (0.20, 0.5) 两规模均远低于 0.8。d=0.5 则全部 12 格两规模
  均达 0.8（最低 0.857）。即 12×30 的达标依赖 ICC 不超过约
  0.10 且 rho 不高；若真实种子间方差接近 ICC=0.20，须再加
  种子（加回合消不掉 tau^2/S 下限），15×30 也不够。ICC/rho
  为先验假设非实测，不得用正式数据反推改规模。
  八系统配对：stats.paired_systems_bootstrap 以同一份两阶段
  索引（先抽种子、再抽种子内回合）同时施加于全部系统，保持
  同题配对；形状不一致抛错不静默对齐。
- 协议 v1.1 哈希已冻结（f1d3d869…）；封存集组合哈希待独立保管方，sealed.py 仅提供格式工具。
- 计算成本表、TOST 原始界、弃权阈值已整表写入协议 v1.1 并冻结
  （2026-12-23，docs/protocol-v1.1.md）；常数性质为约定而非物理测量，
  正式分析须附 ±50% 缩放敏感性（协议 4.1）。

第 12 节前置状态（增量6，2026-12-23）：BF01、金标准集、判定脚本与冻结哈希清单已实现（decision.py 读归档 JSON 输出六维判定/证伪冲突矩阵/消融，缺失维度明示 not_available；freeze-manifest.json 登记协议/环境/指标/判定脚本/金标准 manifest 哈希，sealed_combo_hash 为 null 明示未登记）；增量 36 后清单已含 v1.4 附录哈希与 12 个正式种子冻结登记，剩余仅 R8/封存集独立保管方与组合哈希一项未关闭，正式仿真仍不开跑；规模由 Navi/Muse 定夺、不需 WL 确认（2026-12-25 新规）。协议 v1.3 已于 2026-12-24 经 WL 本人批准冻结（608 行 6b0e205b…，取代 v1.2）；v1.4 附录已于增量 35 定夺冻结（681 行 b6e18b4c…）。

开放问题在代码中的位置（规格 9.7）：
- O1 多目标仲裁：增量 13 裁决草案已落地（modules.IntrinsicMotivation
  四维需求账本 Pareto 前沿选择、硬约束先行、余量决定探索幅度、
  消融回退标量；口径以 v1.4 附录 F 节为准、已冻结）。仅仲裁已实现
  的四探索目标，亲和/能力目标与长期冲突触发诊断未实现，O1 未关闭。
- O2 残差归因可辨识性：增量 44 已定义（有界段 4/15，tanjie/residual_attribution.py，论证 docs/o2-residual-attribution.md）：四门（分离 TV≥0.50/样本预算/后验≥0.80边际≥0.30/嵌套零模型改善≥0.10 nats）全过才 identified、否则恒 undecided，判别探针电池四探针只用现有动作集、最小 16 次代价 68 在预算内，十对来源签名分离均≥0.65；阈值与签名事前写死未校准（先验线），diagnose 启发式后验按本定义恒 undecided 不得作判定依据，故障注入验证未做，O2 未关闭。同增量工件链绑定补述（Mlin 审查）：held/position 与 mass probe 每条记录带 runner_chain（run_id+种子+回合标识+协议哈希+审计步+记录摘要），跨回合借记录/工件内重放/报告与 provenance 不一致即使重算摘要也具名拒绝；跨运行重放登记表增量 45 已实现（见下）。增量 45 S10 观察维处置（有界段 5/15，增量 35 定夺 (b) 降级标注 + (i) 只登记不提交落地机检）：残差来源平行登记（intervention/observation/pretrain/unspecified，未标注 fail-closed），结构诊断触发、冷却与沙盒改善证据只认 intervention——观察/预训练残差再多再大不触发不提交，被排除事件具名计数进留档；观察维降级字段（learning_evidence=False、不进六维判定）进 runner summary 与 decision.py 报告（判定脚本哈希随 freeze-manifest 重登记，协议/附录/正式种子不变）。Mlin 审查并入两条：run_id 全局唯一登记表（tanjie/run_registry.py，append-only 哈希链+文件锁，submit_probe_artifact 提交时登记，同一 run_id 或 artifact_digest 重复提交/整份重放具名拒绝；无签名、伪造抢先首次登记与登记表整体替换仍未关，如实标注）；O2 归因判定顺序与判别干预要求事前写死（DECISION_ORDER 九步、电池固定序、context provenance、门序分离→样本/预算→嵌套零模型→后验，归因本身永不直接提交）。S10 仍触发（结构性零信息未改环境），处置为降级+纪律机检、不冒充修复；O2/O3 未关闭。增量 46 结构可塑预判定消融（有界段 6/15，docs/structure-ablation-2026-12-29.md + structure_ablation.py）：C/F 配对唯一变量结构开关，试点种子 0–7（4–7 新登记试点永不进正式集）每关 5 回合，判读线预写（配对差 F−C 中位数 >0 且 ≥6/8 种子同向、主终点干预/迁移两关均须成立）；结果干预 +0.0010/6-8 刚过线、迁移 +0.0022/5-8 散乱不过线、变天 +0.0011/4-8，预判定无方向信号——三关中位/均值全正但量级近零右尾驱动，结构贡献未证实维持、无负方向证伪信号，不改默认不改判据，正式消融 d≥0.35 只认正式判定；S10 降级绕过不记已关闭。下一项正式判定准备（保管方登记、判定脚本终检）。
- O3 干预一致性：增量 38 已定义可执行三子测试（可操纵性/
  映射不变性/模块性，阈值事前写死，证据不足永不通过，
  tanjie/intervention_consistency.py，论证
  docs/o3-intervention-consistency.md）。审计结论：当前 SCM
  条件变量 color/shape/mass/hidden 后验分格均无 do 接口、
  结构性不通过，现有「干预预测」实为条件预测
  P(y|属性,动作)；held/位置有 do 接口未送测。增量 39 门控
  接入留档：runner 每次运行工件携带 o3_gate_archive（阈值
  标注先验线非校准线、分格粒度预写死、do_claims_allowed
  当前为空），check_do_claim 对未通过变量的 do 声称机检
  拒绝并点名；预测路径本身未改、条件预测照常运行，O3
  未关闭。增量 40 堵 Mlin 增量 39 审核点名的假绿面：送审
  报告须携带来源记录与 SHA-256 摘要，门控从记录重算
  verdict、不采信自报（伪造 verdict-only 报告曾实测可放行，
  现具名拒绝进 rejected_reports；同一变量多份报告须全
  pass 才放行）。摘要只绑报告与所附记录一致，不证明记录
  来自真实环境运行。下一候选：held/位置真实送测（记录须
  由 runner 工件链产生）或 O2 残差归因定义。增量 42
  held/position 真实送测（有界段 2/15，协议
  o3-held-position-probe-v1 事前写死：种子 0–3、context=
  回合标识、outcome 环境真值位移、非后代预注册
  color/shape/mass）：记录由 runner 工件链同步产生并绑定
  审计日志与真值快照，三子测试全 pass，probe 工件
  do_claims_allowed=['held','position']；SCM 条件变量仍无
  do 接口，普通运行留档不冒充送测结论，O3 未关闭。增量 43
  mass 真 do 接口（有界段 3/15，adjust_mass 加减负重只改
  质量档、R4 与 push/lift 代价按新质量结算；协议
  o3-mass-probe-v1 事前写死：种子 0–3、context=回合标识、
  outcome=lift 审计代价真值、非后代预注册
  color/shape/held/position）：记录由 runner 工件链同步
  产生并带 runner_chain 绑定字段，三子测试全 pass，probe
  工件 do_claims_allowed=['mass']；color/shape/hidden 仍无
  do 接口，普通运行留档不冒充送测结论，O3 未关闭。增量 41
  有界继续定夺（Navi 2026-12-29，计划
  docs/bounded-continuation-plan.md）：10–15 个增量内走到
  正式判定，死线增量 55 不自动续期；定位降为方法论资产，
  下一段先证 do 声称过门，停信号（正式 C−G 同负过证伪线/
  do 改造后结构贡献零）与继续门槛（C 不输 d>−0.2 且一模块
  消融 d≥0.35）事前写死，证不出按转向/终止走。

协议内部冲突裁决（已写入协议 v1.1 并冻结，2026-12-23）：
1. 简单难度允许 R1/R2 重复、谓词不同；跨难度比较须报告规则类型
   多样性协变量（协议 2.2/2.3）。协变量报告已实现：回合级
   difficulty + rule_type_diversity（类型集/计数/集合大小/Shannon
   熵/有效类型数 2^H/diversity_index，定义见 rules.rule_type_diversity），
   runner summary 按阶段与难度聚合、顶层 rule_type_diversity_covariate
   总表（跨关按难度 + 阶段×难度矩阵）；评估方字段，智能体不可见。
   此项已从协议第 12 节前置欠账移除。协变量已真进分析：
   stats.stratified_paired_analysis 按 distinct_type_count 分层做
   分层模型配对比较、逆方差合并并报告异质性 Q 与 crude 对照。
   distinct 为主协变量；Shannon 熵、有效类型数 2^H、diversity_index
   是 distinct 与类型计数的确定性变换，不作独立证据重复计入。
2. 1.2 改写区分被压者不可推、支撑者可移（R3 优先），链式支撑
   测试覆盖为验收项（协议 1.2）。环境已强制：被压者 push 返回
   object_pressed 扣 1 不变，底层支撑者移走后上层链式倒塌。
3. 变天时点第 80-120 步（200 步上限的 40%-60%），提前终止单独
   报告、报告暴露率、变天指标只算实际暴露回合（协议 2.5），
   代码已采纳（见审查修复 2）。

灵感来源（增量 7，2026-12-23）：ntps-proto（HEAD b03e3e7，README
自述结论含负结论、未独立复现）映射表见 docs/inspiration-ntps.md。
已用：M5 覆盖是杠杆→状态-动作覆盖计数与新颖度
1/sqrt(1+count) 和信息增益并列评分（权重可配、默认 0.01；
增量 19 起 SystemConfig.coverage_exploration 默认关、只留
消融臂显式开启，关不等于删，只登记实际执行干预，
G/E 基线不读覆盖项）；M6b 嵌套零模型→沙盒边际基线明示为
nested_null、诊断恒带 nested_null_check 与 mismatch_warning
进留档（M6c 失配误报教训，数值不可迁移）；M3 几何路线不用、
强基线纪律已用。增量 9（2026-12-24）：M6 隐藏源剖面→隐藏
类别联合后验落地（联动/锚点观测更新、预测后验混合、消融开关、
合成联动场景后验集中到真值类且无信号不虚假集中，测试
test_hidden_posterior.py）。增量 10（2026-12-24）：枚举计算
成本进常数表记账（hidden_posterior_per_hypothesis 按假设数
收费、指数成本明示、消融不收费、配置哈希更新，常数变更须
协议修订整表重新冻结）；防泄漏测试覆盖后验新路径（证据仅自
可见转移、StepFeedback 无后验真值、窄接口不可达隐藏真值）；
枚举/先验/混合口径见 v1.4 冻结附录 docs/protocol-v1.4-appendix-draft.md
（增量 35 冻结生效，定夺记录 H 节）。待用：集成分歧信号、诊断层
嵌套零模型检验、阈值失配校准、成对相互作用项——均未实现。
覆盖与警告只改探索启发式与留档呈现，不改变任何判定口径；
覆盖权重为代码层约定，正式实验前须冻结或降级，并对 G/E
消融证明增量，不预设有效。

纪律声明：本代码不实现 R8 内容、不访问任何封存集；冒烟数值不构成
框架成立/不成立的证据（协议 11.4：第三方复现前只称内部验证）。
