# O3 干预一致性测试定义（增量 38，2026-12-27）

规格 9.4 硬条件：每个因果变量必须有明确 do 操作接口与可观测
干预结果；潜状态到因果变量的映射须通过干预一致性测试，通不过
的变量不许进入 SCM 参与 do-演算。规格 9.7 将其列为开放问题
O3（如何定义与通过，未定）。本文件给出可执行定义，代码在
`tanjie/intervention_consistency.py`，stated case 在
`tests/test_increment38.py`。O3 由此从「未定义」推进到「已定义、
已审计、未接入门控」，**不关闭**。

## 定义：三个子测试

对候选变量 X，收集实际执行的干预记录（do 值、干预后实测 X 值、
context 标识、结果变量、声明的非后代实测值），逐项判定：

| 子测试 | 判据 | 失败含义 |
|---|---|---|
| 可操纵性 manipulability | ≥2 个 do 值各实际执行 ≥8 次；实测值 == do 值的比例 ≥0.95 | 无 do 接口，或 do 不能可靠设定 X |
| 映射不变性 invariance | 同一 do 值下结果分布跨 context（每 context ≥4 样本）的最大总变差 ≤0.20 | 潜变量划分/测量通道随 context 漂移 |
| 模块性 modularity | 每个声明的非后代分布跨 do 值的最大总变差 ≤0.20 | 胖手干预：效应不可归因于 X 本身 |

判定纪律：任一 fail → 总判定 fail；无 fail 但有
insufficient_evidence（样本/context/非后代声明不足）→ 总判定
insufficient_evidence，证据不足永不通过；三项全 pass 才 pass。
不合成总分，报告逐项给出计数、实测值与阈值。

阈值（8 / 0.95 / 4 / 0.20 / 0.20）事前写死在代码
`THRESHOLDS`，是代码层约定，未用任何试点或正式数据拟合
（不计调参账；若日后依数据改动，须记账并走协议冻结）。正式
实验若引用本测试判定，阈值须先进协议附录冻结。

## 外部依据与取舍

- Pearl《Causality》的模块性/自治性：干预只替换目标变量的
  结构方程、其余机制不变——对应模块性子测试与「无 do 接口
  不得称 do」的纪律。采纳为定义骨架。
- Peters、Bühlmann、Meinshausen 的不变性原则（不变因果预测）：
  真因果机制在不同干预/context 下保持不变——对应不变性子
  测试，但本处用总变差距离做有限样本操作化，不做其假设检验
  机器（样本量与多重性纪律留待正式冻结时定）。
- 因果表征学习（Schölkopf 等）的干预一致性/可辨识性讨论：
  潜变量须由干预效应锚定才可辨识——对应「推断量
  （hidden 后验分格）无 do 接口即不通过」。其可辨识性定理
  假设（充分干预、机制独立性）本环境不满足，不声称套用。

## 对当前 SCM 的审计结论（结构事实，非冒烟数值）

`audit_current_scm_variables()` 对照 env 动作集
（observe/wait/push/lift/drop/toggle）：

- color / shape / mass / hidden_posterior_bin：**无 do 接口，
  结构性 fail**。没有任何动作能设定颜色/形状/质量，后验分格
  是推断量。现有 SCM「干预预测」实为条件预测
  P(y | 属性, 动作)，不是 P(y | do(属性))——文档与代码注释
  此后应按此口径表述，不得以 do 语言冒充。
- held / position：有 do 接口（lift/drop、push/drop，受阻挡与
  占用约束），但未进 SCM 条件集、无送测记录，判定
  insufficient_evidence。它们是首批可真正送测的候选变量。

## 诚实边界与下一步

- 本增量只定义 + 审计，**未把门控接进预测/留档路径**：现有
  条件预测照常运行，只是其因果语言被本审计降级标注。接入门控
  （报告进 runner 留档、变量注册表带 verdict）为下一增量候选。
- 合成 stated case 只证明判定机制按设计运行（干净变量 pass、
  不可靠 do / context 漂移 / 胖手各 fail、证据不足不通过），
  不证明任何真实变量能通过。
- O2（残差归因可辨识性）仍未定义，是 O 系列下一项；其判别性
  干预设计可复用本文件的记录格式。

## 增量 39：门控接留档（2026-12-28）

采纳 Mlin 增量 38 审核：下一增量先门控接留档再 O2；阈值
标注先验线非校准线；分格粒度预写死防变相调参。落地：
`gate_archive()` 随 runner 每次运行工件输出
（`o3_gate_archive`），含阈值（`prior_not_calibrated`）、
粒度（context=回合标识、outcome/非后代/do 值均原值不合并
不分箱；改粒度=改定义须留痕计调参）、变量审计、
`do_claims_allowed`（仅三子测试全 pass 者，当前为空）与
`prediction_claim=conditional_not_do`。`check_do_claim`
机检 do 声称，未通过者拒绝并点名 verdict 与原因。
边界：只接留档与声称机检，未改预测路径、未送测
held/position，O3 未关闭；无新跑、无新调参（24/50）。

## 增量 40：报告绑定来源记录（2026-12-29）

Mlin 增量 39 审核点名假绿面属实：`gate_archive(extra_reports=
[{"variable": "color", "verdict": "pass"}])` 曾实测把 color
放进 `do_claims_allowed`——自报 verdict 即放行依据。修复：
`evaluate()` 报告携带序列化来源记录（`records`，值按
[类型名, 原值] 编码防 1 与 "1" 撞摘要）与 `records_digest`
（SHA-256）；`gate_archive` 逐份校验——缺记录
（missing_source_records）、摘要不符
（records_digest_mismatch）、记录 target 与 variable 不符
（record_target_mismatch）、自报 verdict 与从记录重算不一致
（verdict_mismatch）者进 `rejected_reports` 具名拒绝，
`check_do_claim` 拒绝理由点名送审被拒；`submitted_reports`
存重算报告而非自报原件；同一变量多份被接受报告须全部
pass 才放行，防挑一份 pass 送审。

诚实边界：摘要只证明「报告与所附记录一致、verdict 由这些
记录重算得出」，**不证明记录来自真实环境运行**——合成记录
照样能自洽通过。记录来源真实性靠 runner 工件链与
held/position 真实送测增量（记录须由运行产生并随工件
留档），在此之前 do_claims_allowed 为空的现状不变、O3
未关闭。无新跑、无新调参（24/50）。
